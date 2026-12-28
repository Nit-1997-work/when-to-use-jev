"""Google Gemini Decision 2 re-rankers mirroring all four Jev formulations via the gateway `/v1/decisions` API.

Every request carries the same information Jev and Gemini get: the query and each candidate's title, brand, and color
under a short id, plus the label definitions from data/rerank/labels.yaml.
"""

from __future__ import annotations

import json
import time

import httpx2

from jevbench.common.calls import Outcome
from jevbench.common.decisions import (
    DecisionsClient,
    DecisionsReply,
    choice_probabilities,
    predicate_probability,
    score_probabilities,
)
from jevbench.common.settings import Settings
from jevbench.rerank.data import Search
from jevbench.rerank.labels import ESCI_CODE, LEVELS, LabelSet, Level
from jevbench.rerank.ranking import Ranking, expected_gain, fan_out, order_by_scores

NONE_OF_THESE = "none_of_these"


def _level_description(level: Level) -> str:
    return f"{level.means} Not: {level.not_} Example: {level.example}"


def candidates_input(search: Search) -> str:
    """The query and every candidate keyed by its short id, serialized as JSON."""
    payload = {"query": search.query, "candidates": {c.cid: c.shown() for c in search.candidates}}
    return json.dumps(payload, ensure_ascii=False)


def score_question(labels: LabelSet, cid: str) -> dict[str, object]:
    """Score levels run from 0 (worst) to 3 (best): irrelevant, complement, substitute, exact."""
    return {
        "type": "score",
        "name": cid,
        "instructions": f"{labels.instruction} How well does the product `candidates.{cid}` match `query`?",
        "levels": [{"label": name, "description": _level_description(labels.level(name))} for name in reversed(LEVELS)],
    }


def exact_predicate(labels: LabelSet, name: str, product: str) -> dict[str, object]:
    return {
        "type": "predicate",
        "name": name,
        "instructions": (
            f"{labels.instruction} {labels.exact_question} The product is `{product}`; the query is `query`. "
            f"True if: {labels.exact_true} False if: {labels.exact_false}"
        ),
    }


def choice_question(labels: LabelSet, search: Search) -> dict[str, object]:
    choices = [
        {"value": c.cid, "description": json.dumps(c.shown(), ensure_ascii=False)} for c in search.candidates
    ] + [{"value": NONE_OF_THESE, "description": labels.none_of_these}]
    return {
        "type": "choice",
        "name": "best",
        "instructions": f"{labels.instruction} Which product is the best exact match for `query`?",
        "choices": choices,
    }


def _problem(reply: DecisionsReply, calls: int = 1) -> Ranking:
    assert reply.problem is not None
    outcome, error = reply.problem
    if outcome == Outcome.API_ERROR:
        return Ranking(outcome=outcome, latency_ms=reply.latency_ms, calls=calls, error=error)
    return Ranking(
        outcome=outcome,
        calls=calls,
        error=error,
        **reply.measurement(),  # pyright: ignore[reportArgumentType]
    )


def _scored(
    search: Search,
    measured: dict[str, object],
    scores: dict[str, float],
    p_exact: dict[str, float],
    *,
    calls: int = 1,
    blocked_calls: int = 0,
) -> Ranking:
    """Rank by score; a candidate without an answer goes last and counts as missing."""
    cids = [c.cid for c in search.candidates]
    missing = len(cids) - len(scores)
    if not scores:
        return Ranking(
            outcome=Outcome.INVALID_OUTPUT,
            order=cids,
            calls=calls,
            missing_ids=missing,
            blocked_calls=blocked_calls,
            error="no usable answers",
            **measured,  # pyright: ignore[reportArgumentType]
        )
    return Ranking(
        outcome=Outcome.OK,
        order=order_by_scores(scores, cids),
        calls=calls,
        scores=scores,
        p_exact=p_exact,
        exact_confidence=max(p_exact.values()) if p_exact else None,
        missing_ids=missing,
        blocked_calls=blocked_calls,
        **measured,  # pyright: ignore[reportArgumentType]
    )


class _DecisionsReranker:
    def __init__(
        self,
        settings: Settings,
        labels: LabelSet,
        *,
        name: str,
        http_client: httpx2.AsyncClient | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        self.model_requested = settings.decisions_model
        self.labels = labels
        self.client = DecisionsClient(
            settings, model=settings.decisions_model, http_client=http_client, transport=transport
        )

    async def aclose(self) -> None:
        await self.client.aclose()


class DecisionsScore(_DecisionsReranker):
    """One request: a Score question per candidate over the four ESCI levels; rank by expected gain."""

    async def rerank(self, search: Search) -> Ranking:
        questions = [score_question(self.labels, c.cid) for c in search.candidates]
        reply = await self.client.ask(candidates_input(search), questions)
        if reply.problem is not None:
            return _problem(reply)
        scores: dict[str, float] = {}
        p_exact: dict[str, float] = {}
        labels: dict[str, str] = {}
        for c in search.candidates:
            answer = reply.answers.get(c.cid)
            if answer is None:
                continue
            probabilities = score_probabilities(answer)
            if not probabilities:
                continue
            scores[c.cid] = expected_gain(probabilities)
            p_exact[c.cid] = probabilities.get(3, 0.0)
            best = max(probabilities, key=lambda level: probabilities[level])
            if 0 <= best < len(LEVELS):
                labels[c.cid] = ESCI_CODE[LEVELS[len(LEVELS) - 1 - best]]
        ranking = _scored(search, reply.measurement(), scores, p_exact)
        ranking.labels = labels or None
        return ranking


class DecisionsPredBatch(_DecisionsReranker):
    """One request: an "is this an exact match?" Predicate per candidate; rank by probability of yes."""

    async def rerank(self, search: Search) -> Ranking:
        questions = [exact_predicate(self.labels, c.cid, f"candidates.{c.cid}") for c in search.candidates]
        reply = await self.client.ask(candidates_input(search), questions)
        if reply.problem is not None:
            return _problem(reply)
        probs: dict[str, float] = {}
        for c in search.candidates:
            answer = reply.answers.get(c.cid)
            if answer is not None and (prob := predicate_probability(answer)) is not None:
                probs[c.cid] = prob
        return _scored(search, reply.measurement(), probs, probs)


class DecisionsPredPair(_DecisionsReranker):
    """One request per candidate, all in parallel: the query and one product, one Predicate each."""

    async def rerank(self, search: Search) -> Ranking:
        question = [exact_predicate(self.labels, "exact", "product")]
        started = time.perf_counter()
        replies = await fan_out(
            [
                self.client.ask(json.dumps({"query": search.query, "product": c.shown()}, ensure_ascii=False), question)
                for c in search.candidates
            ]
        )
        latency_ms = (time.perf_counter() - started) * 1000
        for reply in replies:
            if reply.problem is not None and reply.problem[0] == Outcome.API_ERROR:
                return Ranking(
                    outcome=Outcome.API_ERROR, latency_ms=latency_ms, calls=len(replies), error=reply.problem[1]
                )
        blocked = sum(1 for r in replies if r.problem is not None and r.problem[0] == Outcome.REFUSED)
        measured = self._sum_measured(replies, latency_ms)
        if blocked == len(replies):
            return Ranking(
                outcome=Outcome.REFUSED,
                calls=len(replies),
                blocked_calls=blocked,
                error="every candidate call was blocked by the safety filter",
                **measured,  # pyright: ignore[reportArgumentType]
            )
        probs: dict[str, float] = {}
        for c, reply in zip(search.candidates, replies, strict=True):
            if reply.problem is not None:
                continue
            answer = reply.answers.get("exact")
            if answer is not None and (prob := predicate_probability(answer)) is not None:
                probs[c.cid] = prob
        return _scored(search, measured, probs, probs, calls=len(replies), blocked_calls=blocked)

    @staticmethod
    def _sum_measured(replies: list[DecisionsReply], latency_ms: float) -> dict[str, object]:
        def total(attr: str) -> int | None:
            values = [getattr(r, attr) for r in replies if getattr(r, attr) is not None]
            return sum(values) if values else None

        return {
            "latency_ms": latency_ms,
            "model_reported": next((r.model_reported for r in replies if r.model_reported), None),
            "input_tokens": total("input_tokens"),
            "output_tokens": total("output_tokens"),
            "reasoning_tokens": total("reasoning_tokens") or 0,
            "cache_hit": any(r.cache_hit for r in replies),
        }


class DecisionsChoice(_DecisionsReranker):
    """One request: a single Choice over the candidate ids plus "none of these"; rank by option probability."""

    async def rerank(self, search: Search) -> Ranking:
        question = [choice_question(self.labels, search)]
        reply = await self.client.ask(json.dumps({"query": search.query}, ensure_ascii=False), question)
        if reply.problem is not None:
            return _problem(reply)
        answer = reply.answers.get("best")
        if answer is None:
            return _scored(search, reply.measurement(), {}, {})
        probabilities = choice_probabilities(answer)
        scores = {c.cid: probabilities[c.cid] for c in search.candidates if c.cid in probabilities}
        ranking = _scored(search, reply.measurement(), scores, {})
        ranking.p_exact = None  # Choice probabilities share one unit of mass; they are not per-candidate P(exact)
        ranking.exact_confidence = 1.0 - probabilities.get(NONE_OF_THESE, 0.0)
        return ranking
