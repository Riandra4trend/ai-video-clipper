"""Targeted repairs for failed QA checks.

Repairs never re-run transcription or editorial stages; they adjust the clip span within
the existing transcript, the framing plan, the audio mix or the encoder, and the caller
re-renders only the affected item.

Kinds:
- ``reclip``: new clip span (boundary / cut-off speech / black head-tail) -> words and
  subtitles rebuilt, every aspect of the clip re-rendered;
- ``reframe``: affected crop/split segments switched to ``fit`` -> re-render that item;
- ``remux``: loudness/clipping -> re-normalize audio with ``-c:v copy`` + limiter;
- ``reencode``: corrupt output -> fresh render with libx264.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from clipper.config import RenderConfig
from clipper.schemas.edl import ClipEDL, FramingPlan, LayoutSegment, RenderSpec, SubtitleWord
from clipper.schemas.qa import QACheck, QAIssue
from clipper.schemas.transcript import Word

MAX_EXTEND_S = 3.0
GOOD_PAUSE_S = 0.3
MIN_GAP_S = 0.03
"""Minimum distance kept between a cut and the nearest word."""
_SENTENCE_END = re.compile(r"[.!?…][\"')\]]*$")

RepairKind = Literal["reclip", "reframe", "remux", "reencode"]
CLIP_ISSUES: tuple[QAIssue, ...] = (
    "black_frames",
    "boundary_start",
    "boundary_end",
    "cut_off_speech",
)
ITEM_ORDER: tuple[QAIssue, ...] = (
    "corrupt",
    "subject_framing",
    "visual_info_outside",
    "loudness",
    "clipping",
)


@dataclass
class RepairPlan:
    issue: QAIssue
    kind: RepairKind
    action: str
    clip: ClipEDL | None = None
    spec: RenderSpec | None = None
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- clip span edits


def rebuild_clip(
    clip: ClipEDL, start: float, end: float, transcript: Sequence[Word] | None
) -> ClipEDL:
    """Clip with a new source span; words re-derived from the transcript when available."""
    if transcript is not None:
        by_index = {w.source_word: w for w in clip.words}
        speakers = sorted(clip.words, key=lambda w: w.source_word)
        words: list[SubtitleWord] = []
        for w in transcript:
            if w.start >= start - 1e-6 and w.end <= end + 1e-6:
                old = by_index.get(w.i)
                speaker = old.speaker if old else _nearest_speaker(speakers, w.i)
                words.append(
                    SubtitleWord(
                        text=w.text,
                        start=round(w.start - start, 4),
                        end=round(w.end - start, 4),
                        speaker=speaker,
                        source_word=w.i,
                    )
                )
    else:
        words = [
            w.model_copy(
                update={
                    "start": round(w.start + clip.start - start, 4),
                    "end": round(w.end + clip.start - start, 4),
                }
            )
            for w in clip.words
            if w.start + clip.start >= start - 1e-6 and w.end + clip.start <= end + 1e-6
        ]
    words.sort(key=lambda w: w.start)
    content_start = start + words[0].start if words else start
    content_end = start + max(w.end for w in words) if words else end
    return clip.model_copy(
        update={
            "start": round(start, 4),
            "end": round(end, 4),
            "content_start": round(content_start, 4),
            "content_end": round(content_end, 4),
            "words": words,
            "transcript": " ".join(w.text for w in words),
        }
    )


def _nearest_speaker(ordered: Sequence[SubtitleWord], index: int) -> str | None:
    if not ordered:
        return None
    best = min(ordered, key=lambda w: abs(w.source_word - index))
    return best.speaker


def _sentence_stop(words: Sequence[Word], k: int) -> bool:
    return k + 1 >= len(words) or bool(_SENTENCE_END.search(words[k].text))


def _pause_stop(words: Sequence[Word], k: int) -> bool:
    return k + 1 >= len(words) or words[k + 1].start - words[k].end >= GOOD_PAUSE_S


CUT_MARGIN_S = MIN_GAP_S + 0.005
"""Distance kept after the last word (a little above the QA threshold, float-safe)."""


def _end_after(words: Sequence[Word], k: int, rc: RenderConfig) -> float | None:
    """Cut in the gap after ``words[k]``: >= CUT_MARGIN_S after it and before the next word.
    None when the next word follows too closely (continuous speech: no clean cut there)."""
    w = words[k]
    if k + 1 >= len(words):
        return w.end + rc.pad_end
    room = words[k + 1].start - w.end
    upper = min(rc.pad_end, room - 0.005)
    if upper < CUT_MARGIN_S:
        return None
    return w.end + min(upper, max(CUT_MARGIN_S, room * 0.6))


def fix_end(
    clip: ClipEDL, transcript: Sequence[Word] | None, rc: RenderConfig
) -> tuple[float, str] | None:
    """New end in a clean gap. Preference: a sentence end (the current last word, then up to
    3 s further, then trimming back), then a clause pause >= 0.3 s (forward, then back).
    Never cuts where the next word follows without a gap."""
    if not clip.words:
        return None
    last_src = clip.start + max(w.end for w in clip.words)
    if transcript is None:
        new_end = last_src + rc.pad_end
        return (new_end, "re-pad end after last word") if abs(new_end - clip.end) > 1e-3 else None
    words = list(transcript)
    pos = {w.i: k for k, w in enumerate(words)}
    k = pos.get(max(clip.words, key=lambda w: w.end).source_word)
    if k is None:
        return None
    # Words after the last clip word that are (partly) inside the current span count too.
    while k + 1 < len(words) and words[k + 1].start < clip.end - MIN_GAP_S:
        k += 1
    first_k = pos.get(min(clip.words, key=lambda w: w.start).source_word, 0)
    forward = []
    j = k + 1
    while j < len(words) and words[j].end <= last_src + MAX_EXTEND_S:
        forward.append(j)
        j += 1
    backward = list(range(k - 1, first_k, -1))
    for stop, label in ((_sentence_stop, "sentence end"), (_pause_stop, "pause")):
        for order, action in (
            ([k], f"move end cut just after the last word ({label})"),
            (forward, f"extend end to the next {label}"),
            (backward, f"trim end back to the previous {label}"),
        ):
            for idx in order:
                end = _end_after(words, idx, rc) if stop(words, idx) else None
                if end is not None:
                    return end, action
    return None


def fix_start(
    clip: ClipEDL, transcript: Sequence[Word] | None, rc: RenderConfig
) -> tuple[float, str] | None:
    """New start inside the gap before the first word, else trimmed to the next clean gap."""
    if not clip.words:
        return None
    first_src = clip.start + min(w.start for w in clip.words)
    if transcript is None:
        new_start = max(0.0, first_src - rc.pad_start)
        return (
            (new_start, "re-pad start before first word")
            if abs(new_start - clip.start) > 1e-3
            else None
        )
    words = list(transcript)
    pos = {w.i: k for k, w in enumerate(words)}
    k = pos.get(min(clip.words, key=lambda w: w.start).source_word)
    if k is None:
        return None
    # Pull in words that start before the cut but are partly inside the clip.
    while k > 0 and words[k - 1].end > clip.start + MIN_GAP_S:
        k -= 1
    prev_end = words[k - 1].end if k > 0 else 0.0
    gap = words[k].start - prev_end
    if gap >= 2 * MIN_GAP_S + 0.02:
        new_start = words[k].start - max(MIN_GAP_S, min(rc.pad_start, gap * 0.6))
        return max(0.0, new_start), "move start cut into the pause before the first word"
    last_k = pos.get(max(clip.words, key=lambda w: w.end).source_word, k)
    j = k + 1
    while j <= last_k and words[j].start - words[j - 1].end < 0.1:
        j += 1
    if j > last_k:
        return None
    room = words[j].start - words[j - 1].end
    return words[j].start - min(rc.pad_start, room * 0.6), "trim start to the next clean gap"


def fix_black(
    clip: ClipEDL, runs: Sequence[Sequence[float]], fps: float
) -> tuple[float, float, str] | None:
    """Trim black runs touching the head/tail without cutting into words."""
    duration = clip.end - clip.start
    frame = 1.0 / fps if fps > 0 else 0.04
    start, end = clip.start, clip.end
    first = min((w.start for w in clip.words), default=duration)
    last = max((w.end for w in clip.words), default=0.0)
    trims = []
    for s, e in runs:
        if s <= frame * 1.5:
            cut = min(e, first - MIN_GAP_S)
            if cut > frame:
                start = clip.start + cut
                trims.append(f"head {cut:.2f}s")
        elif e >= duration - frame * 1.5:
            cut = max(s, last + MIN_GAP_S)
            if duration - cut > frame:
                end = clip.start + cut
                trims.append(f"tail {duration - cut:.2f}s")
    if not trims:
        return None
    return start, end, "trim black " + " and ".join(trims)


# ---------------------------------------------------------------- framing edits


def reframe_to_fit(plan: FramingPlan, check: QACheck, reason: str) -> FramingPlan | None:
    """Switch affected crop/split segments to ``fit``."""
    targets: set[int] = set()
    if check.name == "visual_info_outside":
        for item in check.measured.get("segments", []):
            s, e = item["segment"]
            targets |= {i for i, seg in enumerate(plan.segments) if seg.start == s and seg.end == e}
    else:
        hits = check.measured.get("edge_hits", [])
        for hit in hits:
            targets |= {i for i, seg in enumerate(plan.segments) if seg.start <= hit["t"] < seg.end}
        if not hits or (plan.subject_coverage < 1.0 and "coverage" in check.message):
            targets |= {i for i, seg in enumerate(plan.segments) if seg.layout in ("crop", "split")}
    targets = {i for i in targets if plan.segments[i].layout in ("crop", "split")}
    if not targets:
        return None
    segments: list[LayoutSegment] = []
    for i, seg in enumerate(plan.segments):
        if i in targets:
            seg = LayoutSegment(
                start=seg.start, end=seg.end, layout="fit", reason=f"QA repair: {reason}"
            )
        if segments and segments[-1].layout == "fit" and seg.layout == "fit":
            segments[-1] = segments[-1].model_copy(update={"end": seg.end})
        else:
            segments.append(seg)
    covered = 1.0 if all(s.layout in ("fit", "full") for s in segments) else plan.subject_coverage
    return plan.model_copy(
        update={
            "segments": segments,
            "subject_coverage": max(plan.subject_coverage, covered),
            "notes": [*plan.notes, f"QA repair switched {len(targets)} segment(s) to fit"],
        }
    )


# ---------------------------------------------------------------- planning


def plan_clip_repair(
    checks: Sequence[QACheck],
    clip: ClipEDL,
    transcript: Sequence[Word] | None,
    rc: RenderConfig,
    fps: float,
) -> RepairPlan | None:
    """Clip-level repair for the first failing span issue (aspect independent)."""
    failing = {c.name: c for c in checks if not c.passed and c.severity == "error"}
    black = failing.get("black_frames")
    if black is not None:
        fixed = fix_black(clip, black.measured.get("runs", []), fps)
        if fixed is not None:
            start, end, action = fixed
            new = rebuild_clip(clip, start, end, transcript)
            return RepairPlan(
                "black_frames", "reclip", action, clip=new, details={"start": start, "end": end}
            )
    for issue in ("boundary_start", "boundary_end", "cut_off_speech"):
        if issue not in failing:
            continue
        if issue == "boundary_start":
            fs = fix_start(clip, transcript, rc)
            if fs is None:
                continue
            start, end, action = fs[0], clip.end, fs[1]
        else:
            fe = fix_end(clip, transcript, rc)
            if fe is None:
                continue
            start, end, action = clip.start, fe[0], fe[1]
        if abs(start - clip.start) < 1e-3 and abs(end - clip.end) < 1e-3:
            continue
        new = rebuild_clip(clip, start, end, transcript)
        return RepairPlan(
            issue,
            "reclip",
            action,
            clip=new,
            details={
                "old": [round(clip.start, 3), round(clip.end, 3)],
                "new": [round(start, 3), round(end, 3)],
            },
        )
    return None


def plan_item_repair(checks: Sequence[QACheck], spec: RenderSpec) -> RepairPlan | None:
    """Aspect-level repair for the first failing render issue."""
    failing = {c.name: c for c in checks if not c.passed and c.severity == "error"}
    for issue in ITEM_ORDER:
        check = failing.get(issue)
        if check is None:
            continue
        if issue == "corrupt":
            export = spec.export.model_copy(update={"video_codec": "libx264"})
            return RepairPlan(
                issue,
                "reencode",
                "re-render with libx264",
                spec=spec.model_copy(update={"export": export}),
            )
        if issue in ("subject_framing", "visual_info_outside"):
            if spec.framing is None:
                continue
            plan = reframe_to_fit(spec.framing, check, check.message)
            if plan is None:
                continue
            return RepairPlan(
                issue,
                "reframe",
                "switch affected segments to fit",
                spec=spec.model_copy(update={"framing": plan}),
                details={"segments": [[s.start, s.end, s.layout] for s in plan.segments]},
            )
        if issue in ("loudness", "clipping"):
            return RepairPlan(
                issue, "remux", "re-normalize audio (video copied) + limiter", spec=spec
            )
    return None
