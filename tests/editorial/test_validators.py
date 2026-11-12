"""The validators decide what gets sent back to the model as a repair request."""

from __future__ import annotations

from clipper.editorial.discovery import validate_batch
from clipper.editorial.llm_models import (
    DiscoveryAnswer,
    DiscoveryItem,
    LlmScores,
    MoreContext,
    VerifyAnswer,
)
from clipper.editorial.verify import validate_answer
from clipper.schemas.candidates import Candidate, CandidateFeatures


def _cand(cid: str, s0: int, s1: int) -> Candidate:
    return Candidate(
        id=cid,
        start=0,
        end=1,
        sentence_start=s0,
        sentence_end=s1,
        origin=["heuristic"],
        features=CandidateFeatures(),
        heuristic_score=0,
    )


def _item(cid: str, s: int, e: int) -> DiscoveryItem:
    return DiscoveryItem(
        candidate_id=cid, keep=True, priority=7, reason="r", start_sentence=s, end_sentence=e
    )


def test_discovery_batch_requires_every_id_once_and_bounded_shifts() -> None:
    batch = [_cand("c1", 10, 20), _cand("c2", 30, 40)]
    ok = DiscoveryAnswer(decisions=[_item("c1", 11, 18), _item("c2", 30, 39)])
    assert validate_batch(ok, batch, 100) == []
    missing = DiscoveryAnswer(decisions=[_item("c1", 10, 19)])
    assert any("missing" in e for e in validate_batch(missing, batch, 100))
    shifted = DiscoveryAnswer(decisions=[_item("c1", 2, 19), _item("c2", 30, 39)])
    assert any("at most" in e for e in validate_batch(shifted, batch, 100))
    unknown = DiscoveryAnswer(decisions=[*ok.decisions, _item("c9", 1, 2)])
    assert any("unknown" in e for e in validate_batch(unknown, batch, 100))


def _verify(verdict: str, s: int, e: int, codes: list[str]) -> VerifyAnswer:
    return VerifyAnswer.model_validate(
        {
            "verdict": verdict,
            "more_context": MoreContext(before=0, after=0, reason=""),
            "start_sentence": s,
            "end_sentence": e,
            "scores": LlmScores(
                hook=5, standalone=5, storytelling=5, clarity=5, audience=5, visual=5, novelty=5
            ),
            "title": "t",
            "hook_text": "",
            "description": "",
            "reasons": [],
            "rejection_codes": codes,
            "context_dependencies": [],
            "misrepresentation_risk": 0,
            "confidence": 0.5,
            "editing_notes": [],
            "broll": [],
            "hashtags": [],
        }
    )


def test_verify_answer_must_stay_inside_shown_transcript() -> None:
    assert validate_answer(_verify("approve", 12, 18, []), 10, 20) == []
    assert validate_answer(_verify("approve", 5, 18, []), 10, 20)
    assert validate_answer(_verify("approve", 12, 20, []), 10, 20)
    assert validate_answer(_verify("reject", 12, 18, []), 10, 20)
    assert validate_answer(_verify("reject", 12, 18, ["low_score"]), 10, 20) == []
