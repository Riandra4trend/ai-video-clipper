from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import pytest
from render_helpers import FixedStage

from clipper.config import AppConfig
from clipper.editorial.candidates import CANDIDATES_FILE
from clipper.editorial.edl import EDL_FILE, EdlStage, padded_bounds, snap_time_range
from clipper.editorial.ranking import SELECTION_FILE
from clipper.editorial.verify import VERIFY_FILE
from clipper.errors import ClipperError
from clipper.pipeline.factory import create_job, open_workspace
from clipper.pipeline.stage import Pipeline, RunContext, Stage
from clipper.schemas.candidates import (
    CandidateSet,
    CriterionScores,
    RankedClip,
    Selection,
    Verification,
    VerificationSet,
)
from clipper.schemas.context import Sentence
from clipper.schemas.edl import EDL
from clipper.schemas.job import ClipReview, ManualClip, ReviewFile
from clipper.schemas.media import SourceVideo
from factories import make_structure, make_transcript


def test_padding_never_reaches_neighbouring_words() -> None:
    transcript, _ = make_transcript([("A", "one two three four five six")], word_s=0.3)
    words = transcript.words
    start, end = padded_bounds(transcript, 2, 4, pad_start=1.0, pad_end=1.0, duration=10.0)
    assert words[1].end < start <= words[2].start
    assert words[3].end <= end < words[4].start


def test_padding_is_clamped_to_media_bounds() -> None:
    transcript, _ = make_transcript([("A", "alpha beta")])
    start, end = padded_bounds(transcript, 0, 2, pad_start=5, pad_end=5, duration=0.9)
    assert start == 0.0 and end == 0.9


def test_snap_keeps_only_complete_words() -> None:
    transcript, _ = make_transcript([("A", "one two three four")], word_s=0.5)
    w0, w1 = snap_time_range(transcript, 0.6, 1.6)
    assert (w0, w1) == (1, 3)
    with pytest.raises(ClipperError):
        snap_time_range(transcript, 0.55, 0.6)


LINES = [
    ("A", "Welcome back to the show."),
    ("A", "Rockets need a lot of fuel."),
    ("B", "Most of it burns in minutes."),
    ("B", "Then the stages fall away."),
    ("A", "Orbit is mostly about speed."),
    ("A", "That is the whole trick."),
]


def _verification(cid: str, s0: int, s1: int, sents: Sequence[Sentence]) -> Verification:
    return Verification(
        candidate_id=cid,
        verdict="approve",
        scores=CriterionScores(
            hook=7, standalone=7, storytelling=7, clarity=7, audience=7, visual=7, novelty=7
        ),
        sentence_start=s0,
        sentence_end=s1,
        start=sents[s0].start,
        end=sents[s1 - 1].end,
        title=f"AI {cid}",
        hook_text="",
        reasons=["r"],
        confidence=0.8,
        decision_source="llm",
    )


def test_review_edits_decisions_and_manual_clips_shape_the_edl(cfg: AppConfig) -> None:
    transcript, structure, scenes, _, _ = make_structure(LINES)
    sents, words = structure.sentences, transcript.words
    assert len(sents) == len(LINES)
    ws = open_workspace(cfg)
    src = SourceVideo(
        source_id="0" * 16,
        sha256="0" * 64,
        path="talk.mp4",
        file_size=1,
        duration=transcript.duration,
        container="mp4",
        video=None,
        audio=None,
        ingested_at=datetime.now(UTC),
    )
    ws.save_source(src)
    job = create_job(ws, src, cfg, job_id="reviewjob")
    spans = {"c1": (1, 4, "selected"), "c2": (4, 6, "selected"), "c3": (0, 1, "backup")}
    selection = Selection(
        weights={},
        funnel={},
        clips=[
            RankedClip(
                clip_id=cid, candidate_id=cid, rank=r, final_score=8 - r, breakdown={}, status=st
            )
            for r, (cid, (_, _, st)) in enumerate(spans.items(), start=1)
        ],
    )
    verifications = VerificationSet(
        verifications=[_verification(cid, s0, s1, sents) for cid, (s0, s1, _) in spans.items()]
    )
    last_kept = words[sents[2].word_end - 1]
    tail = words[sents[5].word_start : sents[5].word_end]
    review = ReviewFile(
        clips={
            "c1": ClipReview(end=last_kept.end + 0.1, title="Human title"),
            "c2": ClipReview(decision="reject"),
            "c3": ClipReview(decision="approve"),
            "m02": ClipReview(decision="reject"),
        },
        manual=[
            ManualClip(
                clip_id="m01", start=tail[0].start - 0.1, end=tail[-1].end + 0.1, title="Mine"
            ),
            ManualClip(clip_id="m02", start=sents[0].start, end=sents[0].end),
        ],
    )
    ws.save_review(job.job_id, review)
    empty = CandidateSet(candidates=[], windows_considered=0)
    stages: dict[str, Stage] = {
        "rank": FixedStage("rank", "job", {SELECTION_FILE: selection}),
        "verify": FixedStage("verify", "job", {VERIFY_FILE: verifications}),
        "candidates": FixedStage("candidates", "job", {CANDIDATES_FILE: empty}),
        "structure": FixedStage("structure", "source", {"structure.json": structure}),
        "transcribe": FixedStage("transcribe", "source", {"transcript.json": transcript}),
        "scenes": FixedStage("scenes", "source", {"scenes.json": scenes}),
        "edl": EdlStage(),
    }
    pipeline = Pipeline(RunContext(cfg=cfg, ws=ws, source=src, job=job), stages)
    clips = {c.clip_id: c for c in pipeline.ensure("edl").load(EDL_FILE, EDL).clips}

    assert list(clips) == ["c1", "c2", "c3", "m01", "m02"]
    edited = clips["c1"]  # edited end snaps back to the last complete word; AI choice kept
    assert (edited.status, edited.decision_source, edited.title) == (
        "pending",
        "llm",
        "Human title",
    )
    assert edited.content_end == last_kept.end and edited.transcript.endswith("minutes.")
    assert clips["c2"].status == "rejected"  # kept in the EDL for the record, never rendered
    assert (clips["c3"].status, clips["c3"].decision_source) == ("approved", "human")
    manual = clips["m01"]  # approved by default, ranked after the AI picks
    assert (manual.status, manual.decision_source, manual.rank) == ("approved", "human", 4)
    assert (manual.content_start, manual.content_end, manual.title) == (
        tail[0].start,
        tail[-1].end,
        "Mine",
    )
    assert (clips["m02"].status, clips["m02"].rank) == ("rejected", 5)
