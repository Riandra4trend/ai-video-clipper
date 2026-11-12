"""EDL generation: selected clips (+ human overrides) -> aspect-agnostic edit decisions.

Boundaries snap to word edges with padding that never reaches into neighbouring words, so
clips cannot start or end mid-word. Subtitle timing comes straight from ASR word timings.
Human review edits (review.json) re-run this stage and rendering only - never the LLM.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from clipper.editorial.candidates import CANDIDATES_FILE
from clipper.editorial.ranking import SELECTION_FILE
from clipper.editorial.verify import VERIFY_FILE
from clipper.errors import ClipperError
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.candidates import CandidateSet, Selection, Verification, VerificationSet
from clipper.schemas.context import StructuredContext
from clipper.schemas.edl import (
    EDL,
    BrollSuggestion,
    ClipEDL,
    ClipSpeaker,
    ClipStatus,
    EvidenceRefs,
    SubtitleWord,
)
from clipper.schemas.job import ClipReview, ReviewFile
from clipper.schemas.transcript import Transcript
from clipper.schemas.visual import SceneAnalysis
from clipper.storage.io import write_model

EDL_FILE = "edl.json"
EDGE_GAP_S = 0.03
SNAP_TOL_S = 0.15


def word_speakers(structure: StructuredContext, n_words: int) -> list[str | None]:
    out: list[str | None] = [None] * n_words
    for run in structure.speaker_runs:
        for i in range(run.word_start, min(run.word_end, n_words)):
            out[i] = run.speaker
    return out


def snap_time_range(transcript: Transcript, t0: float, t1: float) -> tuple[int, int]:
    """Half-open word range fully inside [t0 - tol, t1 + tol]."""
    words = transcript.words
    starts = [w.start for w in words]
    w0 = bisect.bisect_left(starts, t0 - SNAP_TOL_S)
    w1 = w0
    while w1 < len(words) and words[w1].end <= t1 + SNAP_TOL_S:
        w1 += 1
    if w1 <= w0:
        raise ClipperError(f"no complete words between {t0:.2f}s and {t1:.2f}s")
    return w0, w1


def sentence_range_for_words(structure: StructuredContext, w0: int, w1: int) -> tuple[int, int]:
    sents = structure.sentences
    s0 = next((s.i for s in sents if s.word_end > w0), 0)
    s1 = next((s.i + 1 for s in reversed(sents) if s.word_start < w1), len(sents))
    return s0, max(s0 + 1, s1)


def padded_bounds(
    transcript: Transcript, w0: int, w1: int, pad_start: float, pad_end: float, duration: float
) -> tuple[float, float]:
    words = transcript.words
    content_start, content_end = words[w0].start, words[w1 - 1].end
    start = content_start - pad_start
    if w0 > 0:
        start = max(start, min(content_start, words[w0 - 1].end + EDGE_GAP_S))
    end = content_end + pad_end
    if w1 < len(words):
        end = min(end, max(content_end, words[w1].start - EDGE_GAP_S))
    return round(max(0.0, start), 3), round(min(duration, end), 3)


DecisionSource = Literal["llm", "heuristic", "human"]


def build_clip(
    *,
    ctx: RunContext,
    clip_id: str,
    rank: int,
    status: ClipStatus,
    decision_source: DecisionSource,
    w0: int,
    w1: int,
    transcript: Transcript,
    structure: StructuredContext,
    scenes: SceneAnalysis,
    speakers_by_word: Sequence[str | None],
    verification: Verification | None,
    candidate_unit_ids: Sequence[str],
    candidate_topic: str | None,
    final_score: float,
    breakdown: Mapping[str, float],
    review: ClipReview | None,
) -> ClipEDL:
    cfg = ctx.cfg
    words = transcript.words
    start, end = padded_bounds(
        transcript, w0, w1, cfg.render.pad_start, cfg.render.pad_end, ctx.source.duration
    )
    s0, s1 = sentence_range_for_words(structure, w0, w1)
    sub_words = [
        SubtitleWord(
            text=w.text,
            start=round(w.start - start, 3),
            end=round(w.end - start, 3),
            speaker=speakers_by_word[w.i],
            source_word=w.i,
        )
        for w in words[w0:w1]
    ]
    talk: defaultdict[str, float] = defaultdict(float)
    for w in words[w0:w1]:
        label = speakers_by_word[w.i]
        if label is not None:
            talk[label] += w.end - w.start
    total = sum(talk.values()) or 1.0
    face_of = {s.label: s.face_track for s in structure.speakers}
    clip_speakers = [
        ClipSpeaker(
            label=label,
            display_name=cfg.profile.speaker_names.get(label),
            share=round(t / total, 3),
            face_track=face_of.get(label),
        )
        for label, t in sorted(talk.items(), key=lambda kv: -kv[1])
    ]
    sents = structure.sentences
    events = sorted({e for s in sents[s0:s1] for e in s.events})
    scene_ids = [sc.i for sc in scenes.scenes if sc.start < end and sc.end > start]
    keyframes = [k.t for k in scenes.keyframes if start <= k.t <= end]
    topic_ids = [t.id for t in structure.topics if t.sentence_start < s1 and t.sentence_end > s0]
    if candidate_topic and candidate_topic not in topic_ids:
        topic_ids.insert(0, candidate_topic)
    v = verification
    title = (
        (review.title if review and review.title else None)
        or (v.title if v else "")
        or (sents[s0].text[:70])
    )
    hook = review.hook_text if review and review.hook_text is not None else None
    if hook is None:
        hook = v.hook_text if v else ""
    broll = []
    if v:
        for b in v.broll:
            bs = max(s0, min(b.sentence_start, s1 - 1))
            be = max(bs + 1, min(b.sentence_end, s1))
            broll.append(
                BrollSuggestion(
                    start=round(max(0.0, sents[bs].start - start), 3),
                    end=round(max(0.0, sents[be - 1].end - start), 3),
                    query=b.query,
                    reason=b.reason,
                )
            )
    return ClipEDL(
        clip_id=clip_id,
        rank=rank,
        status=status,
        decision_source=decision_source,
        source_sha256=ctx.source.sha256,
        source_path=ctx.source.path,
        start=start,
        end=end,
        content_start=words[w0].start,
        content_end=words[w1 - 1].end,
        sentence_start=s0,
        sentence_end=s1,
        transcript=" ".join(w.text for w in words[w0:w1]),
        words=sub_words,
        speakers=clip_speakers,
        title=title.strip(),
        hook_text=hook.strip(),
        description=v.description if v else "",
        hashtags=v.hashtags if v else [],
        editing_instructions=v.editing_notes if v else [],
        broll=broll,
        scores=dict(breakdown),
        final_score=final_score,
        reasons=v.reasons if v else ["added manually during review"],
        evidence=EvidenceRefs(
            candidate_id=v.candidate_id if v else None,
            sentence_ids=(s0, s1),
            topic_ids=topic_ids,
            unit_ids=list(candidate_unit_ids),
            scene_ids=scene_ids,
            keyframe_times=keyframes,
            audio_event_ids=events,
            llm_calls=v.llm_keys if v else [],
        ),
    )


def resolve_status(review: ClipReview | None) -> ClipStatus:
    if review and review.decision == "approve":
        return "approved"
    if review and review.decision == "reject":
        return "rejected"
    return "pending"


class EdlStage(Stage):
    name = "edl"
    version = "1"
    scope = "job"
    deps = ("rank", "verify", "candidates", "structure", "transcribe", "scenes")
    description = "editing decision list"

    def config_slice(self, ctx: RunContext) -> Any:
        return {
            "pad_start": ctx.cfg.render.pad_start,
            "pad_end": ctx.cfg.render.pad_end,
            "speaker_names": ctx.cfg.profile.speaker_names,
            "review": ctx.ws.load_review(ctx.job_id).model_dump(mode="json")
            if ctx.job_id
            else None,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        assert ctx.job is not None
        selection = inputs["rank"].load(SELECTION_FILE, Selection)
        verifs = {
            v.candidate_id: v
            for v in inputs["verify"].load(VERIFY_FILE, VerificationSet).verifications
        }
        cands = {
            c.id: c for c in inputs["candidates"].load(CANDIDATES_FILE, CandidateSet).candidates
        }
        structure = inputs["structure"].load("structure.json", StructuredContext)
        transcript = inputs["transcribe"].load("transcript.json", Transcript)
        scenes = inputs["scenes"].load("scenes.json", SceneAnalysis)
        review: ReviewFile = ctx.ws.load_review(ctx.job.job_id)
        speakers_by_word = word_speakers(structure, len(transcript.words))

        clips: list[ClipEDL] = []
        for ranked in selection.clips:
            rv = review.clips.get(ranked.clip_id)
            human_pick = rv is not None and rv.decision == "approve"
            if ranked.status != "selected" and not human_pick:
                continue
            v = verifs.get(ranked.candidate_id)
            if v is None:
                continue
            sents = structure.sentences
            w0, w1 = sents[v.sentence_start].word_start, sents[v.sentence_end - 1].word_end
            if rv and (rv.start is not None or rv.end is not None):
                t0 = rv.start if rv.start is not None else transcript.words[w0].start
                t1 = rv.end if rv.end is not None else transcript.words[w1 - 1].end
                w0, w1 = snap_time_range(transcript, t0, t1)
            cand = cands.get(ranked.candidate_id)
            clips.append(
                build_clip(
                    ctx=ctx,
                    clip_id=ranked.clip_id,
                    rank=ranked.rank,
                    status=resolve_status(rv),
                    decision_source="human"
                    if (rv and (human_pick and ranked.status != "selected"))
                    else v.decision_source,
                    w0=w0,
                    w1=w1,
                    transcript=transcript,
                    structure=structure,
                    scenes=scenes,
                    speakers_by_word=speakers_by_word,
                    verification=v,
                    candidate_unit_ids=cand.unit_ids if cand else [],
                    candidate_topic=cand.topic_id if cand else None,
                    final_score=ranked.final_score,
                    breakdown=ranked.breakdown,
                    review=rv,
                )
            )
        next_rank = max((c.rank for c in clips), default=0) + 1
        for manual in review.manual:
            rv = review.clips.get(manual.clip_id)
            w0, w1 = snap_time_range(transcript, manual.start, manual.end)
            manual_review = rv or ClipReview(decision="approve", title=manual.title)
            if manual.title and not manual_review.title:
                manual_review = manual_review.model_copy(update={"title": manual.title})
            clips.append(
                build_clip(
                    ctx=ctx,
                    clip_id=manual.clip_id,
                    rank=next_rank,
                    status=resolve_status(manual_review),
                    decision_source="human",
                    w0=w0,
                    w1=w1,
                    transcript=transcript,
                    structure=structure,
                    scenes=scenes,
                    speakers_by_word=speakers_by_word,
                    verification=None,
                    candidate_unit_ids=[],
                    candidate_topic=None,
                    final_score=0.0,
                    breakdown={},
                    review=manual_review,
                )
            )
            next_rank += 1
        edl = EDL(
            job_id=ctx.job.job_id,
            source_id=ctx.source.source_id,
            profile=ctx.cfg.profile.name,
            clips=clips,
        )
        write_model(out_dir / EDL_FILE, edl)
        return {
            "clips": len(clips),
            "approved": sum(1 for c in clips if c.status == "approved"),
            "pending": sum(1 for c in clips if c.status == "pending"),
            "rejected": sum(1 for c in clips if c.status == "rejected"),
            "manual": len(review.manual),
        }
