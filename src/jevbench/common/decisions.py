"""One Gateway `/v1/decisions` call: errors, safety-block mapping, retries, usage, and gateway headers.

Every experiment builds its own `input` string and `questions` list; this module sends them to the LiteLLM gateway's
Decisions endpoint and parses the response back into a structured reply.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import httpx2

from jevbench.common.calls import Outcome, RetryableError
from jevbench.common.gateway import NO_CACHE, header_float, retry_after_s
from jevbench.common.settings import Settings
from jevbench.common.tracing import decisions_llm_span, record_jev_usage

_RETRYABLE_STATUS = frozenset({408, 409, 429, 502, 503, 504})
_SAFETY_MARKERS = (
    "safety",
    "prohibited_content",
    "blocklist",
    "content_filter",
    "recitation",
    "block_reason",
    "'nonetype' object is not iterable",
)


def decisions_url(gateway_base_url: str) -> str:
    """Resolve `{gateway}/v1/decisions` whether `OPENAI_API_BASE` ends with `/v1` or not."""
    base = gateway_base_url.rstrip("/")
    return f"{base}/decisions" if base.endswith("/v1") else f"{base}/v1/decisions"


def _is_safety_block(status_code: int, body_text: str) -> bool:
    if status_code not in (400, 500):
        return False
    lowered = body_text.lower()
    return any(marker in lowered for marker in _SAFETY_MARKERS)


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _float_or_none(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


@dataclass(frozen=True)
class DecisionsReply:
    """What one `/v1/decisions` call returned. `problem` is set when there are no usable answers."""

    latency_ms: float
    answers: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    problem: tuple[Outcome, str] | None = None
    model_reported: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    gateway_upstream_ms: float | None = None
    gateway_overhead_ms: float | None = None
    cache_hit: bool = False

    def measurement(self) -> dict[str, object]:
        """The measured fields every prediction record carries, whatever the answer was."""
        return {
            "latency_ms": self.latency_ms,
            "model_reported": self.model_reported,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "gateway_upstream_ms": self.gateway_upstream_ms,
            "gateway_overhead_ms": self.gateway_overhead_ms,
            "cache_hit": self.cache_hit,
        }


def choice_probabilities(answer: Mapping[str, object]) -> dict[str, float]:
    """Extract `{option_value: probability}` from a Decisions `choice` answer."""
    raw = answer.get("probabilities")
    if not isinstance(raw, list):
        return {}
    out: dict[str, float] = {}
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        value = entry.get("value")
        prob = _float_or_none(entry.get("probability"))
        if isinstance(value, str) and prob is not None:
            out[value] = prob
    return out


def score_probabilities(answer: Mapping[str, object]) -> dict[int, float]:
    """Extract `{level_index: probability}` from a Decisions `score` answer."""
    raw = answer.get("probabilities")
    if not isinstance(raw, list):
        return {}
    out: dict[int, float] = {}
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        value = _int_or_none(entry.get("value"))
        prob = _float_or_none(entry.get("probability"))
        if value is not None and prob is not None:
            out[value] = prob
    return out


def predicate_probability(answer: Mapping[str, object]) -> float | None:
    """Extract the true-probability from a Decisions `predicate` answer."""
    if answer.get("type") != "predicate":
        return None
    return _float_or_none(answer.get("probability"))


def _parse_usage(raw_usage: object) -> tuple[int | None, int | None, int | None]:
    if not isinstance(raw_usage, Mapping):
        return None, None, None
    input_tokens = _int_or_none(raw_usage.get("input_tokens"))
    output_tokens = _int_or_none(raw_usage.get("output_tokens"))
    details = raw_usage.get("output_tokens_details")
    reasoning_tokens = _int_or_none(details.get("reasoning_tokens")) if isinstance(details, Mapping) else 0
    return input_tokens, output_tokens, reasoning_tokens if reasoning_tokens is not None else 0


class DecisionsClient:
    """Sends Decisions API requests through the gateway. One HTTP attempt per call; the runner retries."""

    def __init__(
        self,
        settings: Settings,
        *,
        model: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model or settings.decisions_model
        self._url = decisions_url(settings.gateway_base_url)
        self._headers = {
            "Authorization": f"Bearer {settings.gateway_api_key}",
            "Content-Type": "application/json",
        }
        self._owns_client = http_client is None
        self._client = http_client or httpx2.AsyncClient(timeout=settings.request_timeout_s, transport=transport)

    def request_body(self, input_text: str, questions: Sequence[Mapping[str, object]]) -> dict[str, object]:
        return {
            "model": self.model,
            "input": input_text,
            "questions": list(questions),
            **NO_CACHE,
        }

    async def ask(self, input_text: str, questions: Sequence[Mapping[str, object]]) -> DecisionsReply:
        """One call. Raises `RetryableError` for transient failures; safety blocks return `Outcome.REFUSED`."""
        payload = self.request_body(input_text, questions)
        with decisions_llm_span(self.model, input_text) as span:
            started = time.perf_counter()
            try:
                response = await self._client.post(self._url, headers=self._headers, json=payload)
            except (httpx2.TimeoutException, httpx2.NetworkError, httpx2.RemoteProtocolError) as exc:
                raise RetryableError(f"{type(exc).__name__}: {exc}") from exc
            latency_ms = (time.perf_counter() - started) * 1000

            if response.status_code != 200:
                return self._error_reply(response, latency_ms)

            measured = self._headers_measured(response.headers, latency_ms)
            try:
                body = response.json()
            except (json.JSONDecodeError, ValueError) as exc:
                return DecisionsReply(
                    problem=(Outcome.INVALID_OUTPUT, f"{type(exc).__name__}: {response.text[:300]}"),
                    **measured,  # pyright: ignore[reportArgumentType]
                )
            if not isinstance(body, Mapping):
                return DecisionsReply(
                    problem=(Outcome.INVALID_OUTPUT, f"unexpected JSON body: {type(body).__name__}"),
                    **measured,  # pyright: ignore[reportArgumentType]
                )

            input_tokens, output_tokens, reasoning_tokens = _parse_usage(body.get("usage"))
            model_reported = body.get("model") if isinstance(body.get("model"), str) else None
            measured.update(
                {
                    "model_reported": model_reported,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "reasoning_tokens": reasoning_tokens,
                }
            )
            raw_answers = body.get("answers")
            if not isinstance(raw_answers, list):
                return DecisionsReply(
                    problem=(Outcome.INVALID_OUTPUT, f"response missing answers list: {str(body)[:300]}"),
                    **measured,  # pyright: ignore[reportArgumentType]
                )
            answers: dict[str, Mapping[str, object]] = {
                str(item["name"]): item for item in raw_answers if isinstance(item, Mapping) and "name" in item
            }
            record_jev_usage(
                span,
                model_reported=model_reported or self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                answer=dict(answers),
            )
            return DecisionsReply(answers=answers, **measured)  # pyright: ignore[reportArgumentType]

    @staticmethod
    def _headers_measured(headers: Mapping[str, str], latency_ms: float) -> dict[str, object]:
        return {
            "latency_ms": latency_ms,
            "gateway_upstream_ms": header_float(headers, "x-litellm-response-duration-ms"),
            "gateway_overhead_ms": header_float(headers, "x-litellm-overhead-duration-ms"),
            "cache_hit": "x-litellm-cache-key" in headers,
        }

    @staticmethod
    def _error_reply(response: httpx2.Response, latency_ms: float) -> DecisionsReply:
        text = response.text[:500]
        if _is_safety_block(response.status_code, text):
            return DecisionsReply(
                latency_ms=latency_ms,
                problem=(Outcome.REFUSED, f"HTTP {response.status_code} safety block: {text}"),
                gateway_upstream_ms=header_float(response.headers, "x-litellm-response-duration-ms"),
                gateway_overhead_ms=header_float(response.headers, "x-litellm-overhead-duration-ms"),
                cache_hit="x-litellm-cache-key" in response.headers,
            )
        if response.status_code in _RETRYABLE_STATUS or response.status_code >= 500:
            raise RetryableError(f"HTTP {response.status_code}: {text}", retry_after_s=retry_after_s(response.headers))
        return DecisionsReply(
            latency_ms=latency_ms, problem=(Outcome.API_ERROR, f"HTTP {response.status_code}: {text}")
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
