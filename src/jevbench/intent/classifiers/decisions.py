"""Google Gemini Decision 2 as an intent classifier: one Choice question over the intent catalog."""

from __future__ import annotations

import httpx2

from jevbench.common.decisions import DecisionsClient, choice_probabilities
from jevbench.common.settings import Settings
from jevbench.intent.classifiers.base import Outcome, Prediction
from jevbench.intent.intents import Intent, IntentCatalog

QUESTION_ID = "intent"


def _describe(intent: Intent) -> str:
    return f"{intent.means} Not: {intent.not_}" if intent.not_ else intent.means


class DecisionsClassifier:
    def __init__(
        self,
        settings: Settings,
        catalog: IntentCatalog,
        name: str = "decisions",
        *,
        http_client: httpx2.AsyncClient | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        self.model_requested = settings.decisions_model
        self._allowed = set(catalog.names)
        self._question: dict[str, object] = {
            "type": "choice",
            "name": QUESTION_ID,
            "instructions": catalog.instruction,
            "choices": [{"value": intent.name, "description": _describe(intent)} for intent in catalog.intents],
        }
        self._client = DecisionsClient(
            settings, model=settings.decisions_model, http_client=http_client, transport=transport
        )

    def request_body(self, text: str) -> dict[str, object]:
        return self._client.request_body(text, [self._question])

    async def classify(self, text: str) -> Prediction:
        reply = await self._client.ask(text, [self._question])
        if reply.problem is not None:
            outcome, error = reply.problem
            if outcome == Outcome.API_ERROR:
                return Prediction(outcome=outcome, intent=None, latency_ms=reply.latency_ms, error=error)
            return Prediction(outcome=outcome, intent=None, error=error, **reply.measurement())  # pyright: ignore[reportArgumentType]

        answer = reply.answers.get(QUESTION_ID)
        base = reply.measurement()
        choice = answer.get("choice") if isinstance(answer, dict) else None
        if not isinstance(choice, str) or choice not in self._allowed:
            return Prediction(
                outcome=Outcome.INVALID_OUTPUT,
                intent=None,
                error=f"unexpected answer: {answer!r:.300}",
                **base,  # pyright: ignore[reportArgumentType]
            )
        probabilities = choice_probabilities(answer) if isinstance(answer, dict) else {}
        raw_conf = answer.get("confidence") if isinstance(answer, dict) else None
        confidence = (
            float(raw_conf)
            if isinstance(raw_conf, int | float) and not isinstance(raw_conf, bool)
            else probabilities.get(choice)
        )
        return Prediction(
            outcome=Outcome.OK,
            intent=choice,
            confidence=confidence,
            probabilities=probabilities or None,
            **base,  # pyright: ignore[reportArgumentType]
        )

    async def aclose(self) -> None:
        await self._client.aclose()
