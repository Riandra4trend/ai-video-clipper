from __future__ import annotations

import json
from pathlib import Path

import pytest

from clipper.config import ReasoningConfig
from clipper.errors import BudgetExceededError, QuotaExceededError, ReasoningValidationError
from clipper.reasoning import engine as engine_mod
from clipper.reasoning.base import (
    BackendResponse,
    ReasoningBackend,
    ReasoningRequest,
    TransientBackendError,
)
from clipper.reasoning.engine import ReasoningEngine
from clipper.schemas.common import LenientModel
from clipper.schemas.usage import TokenUsage
from clipper.storage.db import Registry


class Answer(LenientModel):
    verdict: str
    score: float


class FakeBackend(ReasoningBackend):
    name = "fake"

    def __init__(self, responses: list[dict[str, object] | Exception]) -> None:
        self.responses = list(responses)
        self.requests: list[ReasoningRequest] = []

    def available(self) -> tuple[bool, str]:
        return True, "fake"

    def default_model(self) -> str | None:
        return "fake-1"

    def complete(self, request: ReasoningRequest, workdir: Path) -> BackendResponse:
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return BackendResponse(
            data=item, text=json.dumps(item), usage=TokenUsage(input_tokens=100, output_tokens=10)
        )


def _engine(tmp_path: Path, backend: FakeBackend, **cfg: object) -> ReasoningEngine:
    return ReasoningEngine(
        ReasoningConfig.model_validate(cfg),
        Registry(tmp_path / "db.sqlite"),
        job_id="job",
        source_id="src",
        workdir=tmp_path / "work",
        backend=backend,
    )


def _calls(engine: ReasoningEngine) -> list[tuple[int, str, int]]:
    rows = engine.db.query("SELECT cache_hit, status, attempts FROM llm_calls ORDER BY id")
    return [(r["cache_hit"], r["status"], r["attempts"]) for r in rows]


def test_identical_question_is_answered_from_cache(tmp_path: Path) -> None:
    backend = FakeBackend([{"verdict": "approve", "score": 8}])
    engine = _engine(tmp_path, backend)
    first = engine.call("verify", "sys", "prompt", Answer)
    second = engine.call("verify", "sys", "prompt", Answer)
    assert len(backend.requests) == 1
    assert not first.cache_hit and second.cache_hit
    assert second.value == first.value
    assert _calls(engine) == [(0, "ok", 1), (1, "ok", 0)]


def test_invalid_answer_is_repaired_with_validator_feedback(tmp_path: Path) -> None:
    backend = FakeBackend([{"verdict": "approve"}, {"verdict": "approve", "score": 7}])
    engine = _engine(tmp_path, backend)
    result = engine.call("verify", "sys", "prompt", Answer)
    assert result.value.score == 7 and result.attempts == 2
    repair_prompt = backend.requests[1].prompt
    assert repair_prompt.startswith("prompt") and "score" in repair_prompt
    assert "Correction required" in repair_prompt


def test_semantic_validation_failure_is_not_cached(tmp_path: Path) -> None:
    backend = FakeBackend([{"verdict": "maybe", "score": 1}] * 3)
    engine = _engine(tmp_path, backend, max_repair_attempts=2)

    def only_approve_or_reject(a: Answer) -> list[str]:
        return [] if a.verdict in {"approve", "reject"} else ["verdict must be approve|reject"]

    with pytest.raises(ReasoningValidationError):
        engine.call("verify", "sys", "prompt", Answer, validate=only_approve_or_reject)
    assert len(backend.requests) == 3
    assert engine.db.query("SELECT COUNT(*) AS n FROM llm_cache")[0]["n"] == 0
    assert _calls(engine) == [(0, "invalid", 3)]


def test_budget_stops_new_calls_but_not_cache_hits(tmp_path: Path) -> None:
    backend = FakeBackend([{"verdict": "approve", "score": 8}])
    engine = _engine(tmp_path, backend, max_calls_per_run=1)
    engine.call("verify", "sys", "a", Answer)
    assert engine.call("verify", "sys", "a", Answer).cache_hit
    with pytest.raises(BudgetExceededError):
        engine.call("verify", "sys", "b", Answer)
    assert len(backend.requests) == 1


def test_quota_error_propagates_and_is_recorded(tmp_path: Path) -> None:
    backend = FakeBackend([QuotaExceededError("usage limit reached")])
    engine = _engine(tmp_path, backend)
    with pytest.raises(QuotaExceededError):
        engine.call("verify", "sys", "p", Answer)
    assert _calls(engine) == [(0, "quota", 1)]


def test_transient_errors_are_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "TRANSIENT_DELAYS_S", (0.0,))
    backend = FakeBackend([TransientBackendError("overloaded"), {"verdict": "ok", "score": 1}])
    engine = _engine(tmp_path, backend)
    assert engine.call("verify", "sys", "p", Answer).value.verdict == "ok"


def test_map_keeps_order_and_surfaces_first_failure(tmp_path: Path) -> None:
    engine = _engine(tmp_path, FakeBackend([]), max_parallel=3)
    assert engine.map(lambda x: x * 2, [3, 1, 2]) == [6, 2, 4]

    def boom(x: int) -> int:
        if x == 2:
            raise QuotaExceededError("limit")
        return x

    with pytest.raises(QuotaExceededError):
        engine.map(boom, [1, 2, 3])
