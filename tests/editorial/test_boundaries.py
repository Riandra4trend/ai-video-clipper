"""Clips must not start or end inside an unfinished utterance: repaired when possible,
rejected otherwise."""

from __future__ import annotations

from clipper.config import ScoringConfig
from clipper.editorial.common import complete_sentence_span
from clipper.editorial.ranking import hard_rejections
from clipper.schemas.candidates import Candidate, CandidateFeatures, CriterionScores, Verification
from clipper.schemas.context import ClipDuration, Sentence

# (start, end, terminal): [1] continues [0] after 0.6 s; [3] follows [2] after a 2 s pause;
# [4] -> [5] -> [6] is a three-sentence unfinished chain.
SPANS = [
    (0.0, 4.0, False),
    (4.6, 9.0, True),
    (9.5, 14.0, False),
    (16.0, 20.0, True),
    (20.5, 24.0, False),
    (24.4, 28.0, False),
    (28.3, 32.0, True),
]
SENTS = [
    Sentence(i=i, start=s, end=e, word_start=i, word_end=i + 1, text=f"s{i}", terminal=t)
    for i, (s, e, t) in enumerate(SPANS)
]


def test_span_extends_across_short_unfinished_breaks_only() -> None:
    assert complete_sentence_span(SENTS, 1, 2) == (0, 2)
    assert complete_sentence_span(SENTS, 0, 1) == (0, 2)
    assert complete_sentence_span(SENTS, 3, 4) == (3, 4)
    assert complete_sentence_span(SENTS, 2, 3) == (2, 3)


def test_extension_is_bounded() -> None:
    assert complete_sentence_span(SENTS, 6, 7, max_steps=1) == (5, 7)
    assert complete_sentence_span(SENTS, 6, 7) == (4, 7)


def _verif(s0: int, s1: int) -> Verification:
    return Verification(
        candidate_id="c",
        verdict="approve",
        scores=CriterionScores(
            hook=8, standalone=8, storytelling=8, clarity=8, audience=8, visual=8, novelty=8
        ),
        sentence_start=s0,
        sentence_end=s1,
        start=SENTS[s0].start,
        end=SENTS[s1 - 1].end,
        title="t",
        hook_text="",
        reasons=[],
        confidence=0.9,
        decision_source="llm",
    )


def _codes(s0: int, s1: int) -> list[str]:
    cand = Candidate(
        id="c",
        start=0,
        end=1,
        sentence_start=s0,
        sentence_end=s1,
        origin=["heuristic"],
        features=CandidateFeatures(),
        heuristic_score=0,
    )
    v = _verif(s0, s1)
    return list(
        hard_rejections(v, cand, v.scores, SENTS, ScoringConfig(), ClipDuration(min=1, max=60))
    )


def test_unrepaired_mid_utterance_cuts_are_rejected_regardless_of_speaker() -> None:
    assert "cut_off_ending" in _codes(4, 5)
    assert "cut_off_start" in _codes(5, 7)
    assert _codes(3, 7) == []
