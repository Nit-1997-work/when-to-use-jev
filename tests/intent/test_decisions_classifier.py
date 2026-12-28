from __future__ import annotations

import json
from collections.abc import Callable

import httpx2
import pytest

from jevbench.common.calls import Outcome, RetryableError
from jevbench.common.settings import Settings
from jevbench.intent.classifiers.decisions import DecisionsClassifier
from jevbench.intent.intents import load_catalog

Handler = Callable[[httpx2.Request], httpx2.Response]
CATALOG = load_catalog()


def _http(handler: Handler) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def _ok_choice(intent: str, confidence: float = 0.88) -> dict[str, object]:
    return {
        "model": "google/gemini-decision-2",
        "usage": {"input_tokens": 1435, "output_tokens": 0, "total_tokens": 1435},
        "answers": [
            {
                "type": "choice",
                "name": "intent",
                "choice": intent,
                "confidence": confidence,
                "probabilities": [
                    {"value": intent, "probability": confidence},
                    {"value": "delivery_options", "probability": round(1.0 - confidence, 4)},
                ],
            }
        ],
    }


async def test_decisions_classifier_sends_all_intents_and_parses_prediction(settings: Settings) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.update(json.loads(request.content))
        return httpx2.Response(
            200,
            headers={"x-litellm-response-duration-ms": "210.0", "x-litellm-overhead-duration-ms": "5.0"},
            json=_ok_choice("track_order", 0.92),
        )

    classifier = DecisionsClassifier(settings, CATALOG, http_client=_http(handler))
    try:
        pred = await classifier.classify("where is my order")
    finally:
        await classifier.aclose()

    assert seen["input"] == "where is my order"
    questions = seen["questions"]
    assert isinstance(questions, list) and len(questions) == 1
    choices = questions[0]["choices"]
    assert len(choices) == len(CATALOG.intents)
    assert [opt["value"] for opt in choices] == list(CATALOG.names)
    # Intents with `not` contrast notes include them in the option description.
    with_not = next(i for i in CATALOG.intents if i.not_)
    desc_by_val = {opt["value"]: opt["description"] for opt in choices}
    assert f"Not: {with_not.not_}" in desc_by_val[with_not.name]

    assert pred.outcome == Outcome.OK
    assert pred.intent == "track_order"
    assert pred.confidence == 0.92
    assert pred.probabilities == {"track_order": 0.92, "delivery_options": 0.08}
    assert (pred.input_tokens, pred.output_tokens, pred.reasoning_tokens) == (1435, 0, 0)
    assert (pred.gateway_upstream_ms, pred.gateway_overhead_ms) == (210.0, 5.0)


async def test_decisions_classifier_handles_invalid_refused_error_and_retryable(settings: Settings) -> None:
    def make(handler: Handler) -> DecisionsClassifier:
        return DecisionsClassifier(settings, CATALOG, http_client=_http(handler))

    unknown = await make(lambda _: httpx2.Response(200, json=_ok_choice("not_a_real_intent"))).classify("hi")
    assert unknown.outcome == Outcome.INVALID_OUTPUT

    missing_ans = await make(lambda _: httpx2.Response(200, json={"answers": []})).classify("hi")
    assert missing_ans.outcome == Outcome.INVALID_OUTPUT

    refused = await make(
        lambda _: httpx2.Response(400, json={"error": {"message": "Blocked by SAFETY filter"}})
    ).classify("hi")
    assert refused.outcome == Outcome.REFUSED

    bad = await make(lambda _: httpx2.Response(400, json={"error": {"message": "bad request"}})).classify("hi")
    assert bad.outcome == Outcome.API_ERROR

    with pytest.raises(RetryableError):
        await make(lambda _: httpx2.Response(503, json={"error": "down"})).classify("hi")
