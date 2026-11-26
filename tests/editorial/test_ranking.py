from __future__ import annotations

from clipper.config import ScoringConfig
from clipper.editorial.ranking import rank_clips
from clipper.schemas.candidates import Candidate, CandidateFeatures, CriterionScores, Verification
from clipper.schemas.common import iou
from clipper.schemas.context import ClipDuration
from factories import make_index

TOPICS = ["volcano lava eruption", "ocean whale migration", "desert sand dune", "forest owl night"]
LINES = [
    ("A", f"This part covers {TOPICS[i // 10]} facts number {i} in great detail.")
    for i in range(40)
]
BOUNDS = ClipDuration(min=6, target=15, max=40)


def _cand(cid: str, s0: int, s1: int) -> Candidate:
    return Candidate(
        id=cid,
        start=0,
        end=1,
        sentence_start=s0,
        sentence_end=s1,
        origin=["heuristic"],
        features=CandidateFeatures(face_presence=1.0, completeness=1.0),
        heuristic_score=0.5,
    )


def _verif(cid: str, s0: int, s1: int, score: float, **kw: object) -> Verification:
    index = make_index(LINES)
    sents = index.sentences
    data: dict[str, object] = {
        "candidate_id": cid,
        "verdict": "approve",
        "scores": CriterionScores(
            hook=score,
            standalone=9,
            storytelling=score,
            clarity=score,
            audience=score,
            visual=score,
            novelty=score,
        ),
        "sentence_start": s0,
        "sentence_end": s1,
        "start": sents[s0].start,
        "end": sents[s1 - 1].end,
        "title": cid,
        "hook_text": "",
        "reasons": [],
        "confidence": 0.8,
        "decision_source": "llm",
    }
    data.update(kw)
    return Verification.model_validate(data)


def _rank(verifs: list[Verification], scoring: ScoringConfig | None = None, count: int | None = 5):
    index = make_index(LINES)
    cands = {
        v.candidate_id: _cand(v.candidate_id, v.sentence_start, v.sentence_end) for v in verifs
    }
    return rank_clips(verifs, [], cands, index.sentences, scoring or ScoringConfig(), BOUNDS, count)


def test_no_output_limit_selects_all_qualified_distinct_moments() -> None:
    ranked = _rank([_verif("c1", 0, 5, 9), _verif("c2", 20, 25, 8)], count=None)
    assert [r.status for r in ranked] == ["selected", "selected"]


def test_replay_prioritizes_interest_without_bypassing_quality_rules() -> None:
    index = make_index(LINES)
    a, b = _verif("a", 0, 5, 9), _verif("b", 20, 25, 8)
    cands = {
        v.candidate_id: _cand(v.candidate_id, v.sentence_start, v.sentence_end) for v in [a, b]
    }
    cands["b"].features.replay_interest = 1
    ranked = rank_clips([a, b], [], cands, index.sentences, ScoringConfig(), BOUNDS, 1, 0.5)
    assert ranked[0].clip_id == "b" and ranked[0].status == "selected"
    bad = b.model_copy(update={"misrepresentation_risk": 1})
    ranked = rank_clips([a, bad], [], cands, index.sentences, ScoringConfig(), BOUNDS, None, 0.5)
    assert next(r for r in ranked if r.clip_id == "b").status == "rejected"


def test_duplicate_of_better_clip_is_rejected() -> None:
    ranked = _rank([_verif("c1", 0, 5, 9.0), _verif("c2", 1, 6, 8.0), _verif("c3", 20, 25, 7.0)])
    by_id = {r.clip_id: r for r in ranked}
    assert by_id["c1"].status == "selected" and by_id["c3"].status == "selected"
    assert by_id["c2"].status == "rejected" and "duplicate" in by_id["c2"].rejection_codes


def _token(k: int) -> str:
    letters = "bcdfghjklmnpqrstvwxz"
    return "".join(letters[(k // 20**p) % 20] for p in range(3)) + "o"


def test_partial_overlap_of_long_clips_is_a_duplicate() -> None:
    lines = [("A", " ".join(_token(4 * i + j) for j in range(4)) + ".") for i in range(30)]
    sents = make_index(lines).sentences

    def verif(cid: str, s0: int, s1: int, score: float) -> Verification:
        v = _verif(cid, 0, 1, score)
        return v.model_copy(
            update={
                "sentence_start": s0,
                "sentence_end": s1,
                "start": sents[s0].start,
                "end": sents[s1 - 1].end,
            }
        )

    a, b, c = verif("a", 0, 10, 9.0), verif("b", 7, 17, 8.0), verif("c", 20, 30, 7.0)
    assert iou(a.start, a.end, b.start, b.end) < 0.25
    cands = {
        v.candidate_id: _cand(v.candidate_id, v.sentence_start, v.sentence_end) for v in (a, b, c)
    }
    ranked = rank_clips([a, b, c], [], cands, sents, ScoringConfig(), BOUNDS, 5)
    by_id = {r.clip_id: r for r in ranked}
    assert by_id["a"].status == "selected" and by_id["c"].status == "selected"
    assert by_id["b"].rejection_codes == ["duplicate"]


def test_hard_rules_reject_regardless_of_score() -> None:
    ranked = _rank(
        [
            _verif("risky", 0, 5, 10.0, misrepresentation_risk=0.9),
            _verif("short", 10, 11, 10.0),
            _verif("weak", 20, 25, 2.0),
        ]
    )
    codes = {r.clip_id: r.rejection_codes for r in ranked}
    assert "misrepresentation" in codes["risky"]
    assert "too_short" in codes["short"]
    assert codes["weak"] == ["low_score"]
    assert all(r.status == "rejected" for r in ranked)


def test_weights_change_order_and_overflow_becomes_backup() -> None:
    hooky = _verif(
        "hooky",
        0,
        5,
        7.0,
        scores=CriterionScores(
            hook=10, standalone=9, storytelling=5, clarity=7, audience=7, visual=7, novelty=7
        ),
    )
    story = _verif(
        "story",
        20,
        25,
        7.0,
        scores=CriterionScores(
            hook=5, standalone=9, storytelling=10, clarity=7, audience=7, visual=7, novelty=7
        ),
    )
    hook_heavy = ScoringConfig(weights={"hook": 0.6, "storytelling": 0.1, "standalone": 0.3})
    story_heavy = ScoringConfig(weights={"hook": 0.1, "storytelling": 0.6, "standalone": 0.3})
    assert _rank([hooky, story], hook_heavy, count=1)[0].clip_id == "hooky"
    ranked = _rank([hooky, story], story_heavy, count=1)
    assert ranked[0].clip_id == "story" and ranked[0].status == "selected"
    assert ranked[1].status == "backup"
