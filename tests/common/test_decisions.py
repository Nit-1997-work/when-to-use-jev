from __future__ import annotations

import json
from collections.abc import Callable

import httpx2
import pytest

from jevbench.common.calls import Outcome, RetryableError
from jevbench.common.decisions import (
    DecisionsClient,
    choice_probabilities,
    decisions_url,
    predicate_probability,
    score_probabilities,
)
from jevbench.common.settings import Settings

Handler = Callable[[httpx2.Request], httpx2.Response]


def _http(handler: Handler) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def test_decisions_url_handles_v1_suffix_and_trailing_slashes() -> None:
    assert decisions_url("https://gateway.invalid/v1") == "https://gateway.invalid/v1/decisions"
    assert decisions_url("https://gateway.invalid/v1/") == "https://gateway.invalid/v1/decisions"
    assert decisions_url("https://gateway.invalid") == "https://gateway.invalid/v1/decisions"
    assert decisions_url("https://gateway.invalid/proxy/v1") == "https://gateway.invalid/proxy/v1/decisions"


def test_answer_extractors_handle_valid_and_malformed_payloads() -> None:
    choice = {
        "type": "choice",
        "name": "intent",
        "choice": "track_order",
        "confidence": 0.91,
        "probabilities": [
            {"value": "track_order", "probability": 0.91},
            {"value": "cancel_order", "probability": 0.09},
            {"value": "bad", "probability": "nan"},
        ],
    }
    assert choice_probabilities(choice) == {"track_order": 0.91, "cancel_order": 0.09}
    assert choice_probabilities({"probabilities": "not-a-list"}) == {}

    score = {
        "type": "score",
        "name": "c1",
        "score": 2.8,
        "probabilities": [
            {"value": 0, "label": "irrelevant", "probability": 0.05},
            {"value": 3, "label": "exact", "probability": 0.95},
        ],
    }
    assert score_probabilities(score) == {0: 0.05, 3: 0.95}
    assert score_probabilities({"probabilities": []}) == {}

    assert predicate_probability({"type": "predicate", "name": "c1", "probability": 0.72}) == 0.72
    assert predicate_probability({"type": "predicate", "name": "c1", "probability": True}) is None
    assert predicate_probability({"type": "predicate", "name": "c1"}) is None


async def test_client_sends_no_cache_and_parses_headers_usage_and_answers(settings: Settings) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx2.Response(
            200,
            headers={
                "x-litellm-response-duration-ms": "142.5",
                "x-litellm-overhead-duration-ms": "7.2",
                "x-litellm-cache-key": "hit-123",
            },
            json={
                "model": "google/gemini-decision-2",
                "usage": {"input_tokens": 321, "output_tokens": 0, "total_tokens": 321},
                "answers": [{"type": "choice", "name": "q", "choice": "yes"}],
            },
        )

    client = DecisionsClient(settings, http_client=_http(handler))
    try:
        reply = await client.ask("hello", [{"type": "choice", "name": "q", "instructions": "pick", "options": []}])
    finally:
        await client.aclose()

    assert seen["url"] == "http://gateway.invalid/v1/decisions"
    assert seen["auth"] == "Bearer test"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == "google/gemini-decision-2"
    assert body["cache"] == {"no-cache": True}
    assert reply.problem is None
    assert reply.model_reported == "google/gemini-decision-2"
    assert reply.input_tokens == 321
    assert reply.output_tokens == 0
    assert reply.gateway_upstream_ms == 142.5
    assert reply.gateway_overhead_ms == 7.2
    assert reply.cache_hit is True
    assert reply.answers["q"]["choice"] == "yes"


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (400, {"error": {"message": "Request blocked by PROHIBITED_CONTENT safety filter"}}, Outcome.REFUSED),
        (500, {"error": {"message": "Candidate blocked due to finishReason: SAFETY"}}, Outcome.REFUSED),
        (400, {"error": {"message": "Invalid schema field"}}, Outcome.API_ERROR),
        (200, {"answers": "not-a-list"}, Outcome.INVALID_OUTPUT),
    ],
)
async def test_client_maps_non_retryable_responses(
    settings: Settings, status: int, body: dict[str, object], expected: Outcome
) -> None:
    client = DecisionsClient(settings, http_client=_http(lambda _: httpx2.Response(status, json=body)))
    try:
        reply = await client.ask("text", [])
    finally:
        await client.aclose()
    assert reply.problem is not None
    assert reply.problem[0] == expected


async def test_client_maps_invalid_json_body_to_invalid_output(settings: Settings) -> None:
    client = DecisionsClient(settings, http_client=_http(lambda _: httpx2.Response(200, text="<html>oops</html>")))
    try:
        reply = await client.ask("text", [])
    finally:
        await client.aclose()
    assert reply.problem is not None and reply.problem[0] == Outcome.INVALID_OUTPUT


async def test_client_raises_retryable_error_on_transient_status_and_network_errors(settings: Settings) -> None:
    rate_limited = DecisionsClient(
        settings,
        http_client=_http(lambda _: httpx2.Response(429, headers={"retry-after": "3"}, json={"error": "slow down"})),
    )
    with pytest.raises(RetryableError) as caught:
        await rate_limited.ask("text", [])
    assert caught.value.retry_after_s == 3.0
    await rate_limited.aclose()

    def timeout(_: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("timed out")

    timed_out = DecisionsClient(settings, http_client=_http(timeout))
    with pytest.raises(RetryableError, match="ReadTimeout"):
        await timed_out.ask("text", [])
    await timed_out.aclose()
