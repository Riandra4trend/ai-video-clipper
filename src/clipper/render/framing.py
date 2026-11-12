"""Framing: decide, per clip and output aspect, which source region is shown when.

Inputs are face observations (dense per-clip analysis when available, else the 2 fps
``visual`` samples), scene cuts with shot types, and the clip's words with speaker labels.

Pipeline per clip x aspect:
1. Layout policy from source/target aspect and config (``full`` / ``fit`` / tracked crop /
   per-shot auto choice). Human review overrides win (``method = manual``).
2. Shot spans from scene cuts (hard cuts are free at real cuts); spans shorter than the
   minimum segment length are absorbed by a neighbour.
3. Per span: ``fit`` for screen content, faceless shots or groups wider than any crop;
   ``split`` for two far-apart faces that alternate speaking; otherwise a crop that follows
   the active speaker. Speaker runs shorter than ``hold_s`` are absorbed (hysteresis) and
   every speaker switch is a hard cut placed at the new speaker's first word.
4. Camera path per crop panel: dead-zone + exponential smoothing + speed limit, the face
   box is always kept inside the window; large jumps become hard cuts when the resulting
   segments stay long enough, otherwise a speed-limited pan.
5. ``subject_coverage`` = share of on-screen speech time whose speaker's face box is fully
   visible in the output (measured with the same geometry the compositor uses).
"""

from __future__ import annotations

import itertools
import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from clipper.config import AppConfig, RenderConfig, TrackingConfig
from clipper.errors import ClipperError
from clipper.media.ffmpeg import find_tools
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.render.compositor import (
    Rect,
    base_window,
    box_inside,
    clamp_center,
    segment_at,
    visible_windows,
    window_size,
)
from clipper.schemas.edl import (
    EDL,
    ClipEDL,
    CropKey,
    FramingPlan,
    FramingSet,
    LayoutKind,
    LayoutSegment,
    Panel,
    SubtitleWord,
)
from clipper.schemas.transcript import SpeechRegion
from clipper.schemas.visual import FaceDet, FrameSample, SceneAnalysis, ShotType, VisualAnalysis
from clipper.storage.io import write_model
from clipper.vision.dense import ANALYZER_VERSION, analyze_span

log = logging.getLogger(__name__)

FRAMING_FILE = "framing.json"
MIN_SEGMENT_S = 1.5
SAME_ASPECT_TOL = 0.03
FACE_MARGIN = 0.01
"""Normalized margin kept between the subject's face box and the window edge."""
SPLIT_MAX_ZOOM = 2.0
SPLIT_FACE_SHARE = 0.38
"""Target face height as a share of a split panel's window height."""
JUMP_PERSIST_S = 0.4
GROUP = -2
"""Pseudo track for speech without an on-screen speaker (off-camera voice)."""
GROUP_MIN_S = 2.5
"""Off-screen speech shorter than this keeps the current subject instead of a group shot."""


Policy = Literal["full", "fit", "track", "auto", "split"]
FaceSource = Literal["dense", "sparse", "none"]


# ---------------------------------------------------------------- planner inputs


@dataclass(frozen=True)
class ShotSpan:
    start: float
    end: float
    shot_type: ShotType | None = None


@dataclass
class PlanInputs:
    """Everything the planner needs for one clip; times are clip-relative."""

    duration: float
    samples: list[FrameSample]
    shots: list[ShotSpan]
    words: list[SubtitleWord] = field(default_factory=list)
    speaker_tracks: dict[str, int] = field(default_factory=dict)
    face_source: FaceSource = "sparse"
    notes: list[str] = field(default_factory=list)


@dataclass
class _Span:
    start: float
    end: float
    layout: LayoutKind
    tracks: list[int]
    reason: str
    zooms: list[float] = field(default_factory=list)


# ---------------------------------------------------------------- policy


def layout_policy(
    src_w: int, src_h: int, out_w: int, out_h: int, rc: RenderConfig, override: LayoutKind | None
) -> Policy:
    if override is not None:
        return {"crop": "track", "split": "split", "fit": "fit", "full": "full"}[override]  # type: ignore[return-value]
    ratio = (out_w / out_h) / (src_w / src_h)
    if abs(ratio - 1.0) <= SAME_ASPECT_TOL:
        return "full"
    if out_w > out_h:
        if rc.landscape_layout in ("preserve", "fit"):
            return "fit"
        if rc.landscape_layout == "crop":
            return "track"
        return "fit" if src_h > src_w else "track"
    mode = rc.portrait_layout
    if mode == "fit":
        return "fit"
    if mode == "crop":
        return "track"
    if mode == "split":
        return "split" if rc.allow_split else "track"
    if ratio > 1.0:
        # Target is wider than the source (e.g. 1:1 from 9:16): crop top/bottom.
        return "track"
    return "auto"


# ---------------------------------------------------------------- helpers


def _box(f: FaceDet) -> Rect:
    return f.x, f.y, f.w, f.h


def _union(boxes: Sequence[Rect]) -> Rect:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return x0, y0, x1 - x0, y1 - y0


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _in_span(samples: Sequence[FrameSample], start: float, end: float) -> list[FrameSample]:
    return [s for s in samples if start <= s.t < end]


def _word_at(words: Sequence[SubtitleWord], t: float, idx: list[int]) -> SubtitleWord | None:
    """Word spoken at ``t`` (words sorted; ``idx`` is a moving cursor for monotone queries)."""
    i = idx[0]
    while i < len(words) and words[i].end + 0.15 <= t:
        i += 1
    idx[0] = i
    if i < len(words) and words[i].start - 0.05 <= t:
        return words[i]
    return None


def map_speakers(
    samples: Sequence[FrameSample], words: Sequence[SubtitleWord], min_votes: int = 2
) -> dict[str, int]:
    """Diarization label -> face track by co-occurrence of words and ``active_track``."""
    votes: dict[str, Counter[int]] = {}
    totals: Counter[str] = Counter()
    cursor = [0]
    for s in samples:
        w = _word_at(words, s.t, cursor)
        if w is None or w.speaker is None:
            continue
        totals[w.speaker] += 1
        if s.active_track is not None:
            votes.setdefault(w.speaker, Counter())[s.active_track] += 1
    out: dict[str, int] = {}
    used: set[int] = set()
    ranked = sorted(
        ((c, label, tid) for label, row in votes.items() for tid, c in row.items()),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    for c, label, tid in ranked:
        if label in out or tid in used or c < min_votes:
            continue
        row = votes[label]
        if c >= 0.3 * totals[label] and c >= 0.5 * sum(row.values()):
            out[label] = tid
            used.add(tid)
    return out


def active_timeline(inp: PlanInputs, samples: Sequence[FrameSample]) -> list[int | None]:
    """Per sample: the track that is speaking (mapped diarization label beats mouth cues)."""
    out: list[int | None] = []
    cursor = [0]
    for s in samples:
        w = _word_at(inp.words, s.t, cursor)
        mapped = inp.speaker_tracks.get(w.speaker) if w is not None and w.speaker else None
        if mapped is not None:
            out.append(mapped)
        elif w is not None and s.active_track is not None:
            out.append(s.active_track)
        else:
            out.append(None)
    return out


def _dominant_track(samples: Sequence[FrameSample]) -> int | None:
    score: dict[int, float] = {}
    for s in samples:
        for f in s.faces:
            if f.track >= 0:
                score[f.track] = score.get(f.track, 0.0) + f.w * f.h * (1.0 - abs(f.cx - 0.5))
    return min(score, key=lambda k: (-score[k], k)) if score else None


def _merge_short(
    runs: list[tuple[float, float, int]], min_len: float
) -> list[tuple[float, float, int]]:
    """Absorb runs shorter than ``min_len`` into the longer neighbour (iteratively)."""
    runs = list(runs)
    while len(runs) > 1:
        i = min(range(len(runs)), key=lambda k: (runs[k][1] - runs[k][0], k))
        s, e, _ = runs[i]
        if e - s >= min_len:
            break
        left = runs[i - 1] if i > 0 else None
        right = runs[i + 1] if i + 1 < len(runs) else None
        if left and right and left[2] == right[2]:
            runs[i - 1 : i + 2] = [(left[0], right[1], left[2])]
        elif left and (not right or (left[1] - left[0]) >= (right[1] - right[0])):
            runs[i - 1 : i + 1] = [(left[0], e, left[2])]
        else:
            assert right is not None
            runs[i : i + 2] = [(s, right[1], right[2])]
        # Coalesce equal neighbours created by the merge.
        merged: list[tuple[float, float, int]] = []
        for r in runs:
            if merged and merged[-1][2] == r[2]:
                merged[-1] = (merged[-1][0], r[1], r[2])
            else:
                merged.append(r)
        runs = merged
    return runs


def speaker_runs(
    inp: PlanInputs,
    span_samples: Sequence[FrameSample],
    start: float,
    end: float,
    min_len: float,
) -> list[tuple[float, float, int]]:
    """Subject runs (start, end, track) covering [start, end) with hysteresis.

    Speech with no on-screen speaker (off-camera voice) yields ``GROUP`` runs; silence
    keeps the previous subject."""
    active = active_timeline(inp, span_samples)
    cursor = [0]
    marked: list[int | None] = []
    for s, a in zip(span_samples, active, strict=True):
        speaking = _word_at(inp.words, s.t, cursor) is not None
        marked.append(a if a is not None else (GROUP if speaking else None))
    if not any(a is not None for a in marked):
        dom = _dominant_track(span_samples)
        return [(start, end, dom)] if dom is not None else []
    first = next(a for a in marked if a is not None)
    filled: list[int] = []
    cur = first
    for a in marked:
        if a is not None:
            cur = a
        filled.append(cur)
    runs: list[tuple[float, float, int]] = []
    for i, (s, track) in enumerate(zip(span_samples, filled, strict=True)):
        t0 = start if i == 0 else 0.5 * (span_samples[i - 1].t + s.t)
        if runs and runs[-1][2] == track:
            continue
        if runs:
            runs[-1] = (runs[-1][0], t0, runs[-1][2])
        runs.append((t0, end, track))
    runs = _merge_short(runs, min_len)
    # Group shots only for sustained off-screen speech; short ones keep the subject.
    runs = [r for r in runs if r[2] != GROUP or r[1] - r[0] >= GROUP_MIN_S] or runs
    runs = _merge_short(_close_gaps(runs, start, end), min_len)
    # Snap each switch to just before the new speaker's first word (cut on the speech onset).
    snapped = list(runs)
    for k in range(1, len(snapped)):
        b = snapped[k][0]
        track = snapped[k][2]
        onset = _onset_near(inp, track, b)
        if onset is None:
            continue
        lo = snapped[k - 1][0] + min_len
        hi = snapped[k][1] - min_len
        nb = min(max(onset - 0.1, lo), hi) if lo <= hi else b
        snapped[k - 1] = (snapped[k - 1][0], nb, snapped[k - 1][2])
        snapped[k] = (nb, snapped[k][1], track)
    return snapped


def _close_gaps(
    runs: list[tuple[float, float, int]], start: float, end: float
) -> list[tuple[float, float, int]]:
    """Re-cover [start, end) after dropping runs: each run extends to the next one."""
    out: list[tuple[float, float, int]] = []
    for k, (_, _, track) in enumerate(runs):
        s = start if k == 0 else out[-1][1]
        e = runs[k + 1][0] if k + 1 < len(runs) else end
        if out and out[-1][2] == track:
            out[-1] = (out[-1][0], e, track)
        else:
            out.append((s, e, track))
    return out


def _onset_near(inp: PlanInputs, track: int, t: float) -> float | None:
    """Speech onset of the new subject near a switch at ``t``: its first word when the
    diarization label is mapped to the track, else the word after the largest pause."""
    inv = {tid: label for label, tid in inp.speaker_tracks.items()}
    label = inv.get(track)
    if label is not None:
        for w in inp.words:
            if w.speaker == label and t - 1.0 <= w.start <= t + 0.5:
                return w.start
    best: tuple[float, float] | None = None
    for prev, w in itertools.pairwise(inp.words):
        if t - 1.0 <= w.start <= t + 0.5:
            gap = w.start - prev.end
            if gap >= 0.25 and (best is None or gap > best[0]):
                best = (gap, w.start)
    return best[1] if best else None


def _presence(samples: Sequence[FrameSample]) -> Counter[int]:
    c: Counter[int] = Counter()
    for s in samples:
        for tid in {f.track for f in s.faces if f.track >= 0}:
            c[tid] += 1
    return c


def _median_box(samples: Sequence[FrameSample], track: int) -> Rect | None:
    boxes = [_box(f) for s in samples for f in s.faces if f.track == track]
    if not boxes:
        return None
    return (
        _median([b[0] for b in boxes]),
        _median([b[1] for b in boxes]),
        _median([b[2] for b in boxes]),
        _median([b[3] for b in boxes]),
    )


def _fits_one_window(boxes: Sequence[Rect], ww: float) -> bool:
    if not boxes:
        return True
    u = _union(boxes)
    return u[2] + 2 * FACE_MARGIN <= ww


# ---------------------------------------------------------------- span decisions


def _decide_span(
    inp: PlanInputs,
    span: ShotSpan,
    policy: Policy,
    rc: RenderConfig,
    crop_ww: float,
    split_aspect: float,
    src: tuple[int, int],
    min_len: float,
) -> list[_Span]:
    s0, s1 = span.start, span.end
    if policy == "fit" or policy == "full":
        return [_Span(s0, s1, policy, [], "layout preset")]
    samples = _in_span(inp.samples, s0, s1)
    if inp.face_source == "none":
        return [_Span(s0, s1, "crop", [], "centered crop: face analysis unavailable")]
    if policy == "auto" and span.shot_type == "screen":
        return [_Span(s0, s1, "fit", [], "screen/slide content: show the whole frame")]
    with_faces = sum(1 for s in samples if any(f.track >= 0 for f in s.faces))
    face_share = with_faces / len(samples) if samples else 0.0
    if face_share < 0.3:
        if policy == "auto":
            return [_Span(s0, s1, "fit", [], f"no faces ({face_share:.0%} of samples)")]
        return [_Span(s0, s1, "crop", [], "centered crop: no faces in shot")]
    presence = _presence(samples)
    n = len(samples)
    primary = [t for t, c in presence.most_common() if c >= 0.3 * n]
    boxes = {t: bx for t in primary if (bx := _median_box(samples, t)) is not None}
    group_too_wide = not _fits_one_window(list(boxes.values()), crop_ww)
    if policy == "auto" and len(primary) >= 3 and group_too_wide:
        return [_Span(s0, s1, "fit", [], f"group of {len(primary)} faces wider than a crop")]
    runs = speaker_runs(inp, samples, s0, s1, min_len)
    if not runs:
        return [_Span(s0, s1, "crop", [], "centered crop: no trackable subject")]
    subjects = [r[2] for r in runs]
    speakers = [x for x in subjects if x != GROUP]
    pair = primary[:2]
    both = (
        sum(1 for s in samples if set(pair) <= {f.track for f in s.faces}) / max(1, n)
        if len(pair) == 2
        else 0.0
    )
    can_split = policy in ("auto", "split") and rc.allow_split and len(pair) == 2 and both >= 0.6

    def split_span(rs: float, re_: float, why: str) -> _Span:
        top, bottom = sorted(pair, key=lambda t: (boxes[t][0], t))
        zooms = [_split_zoom(boxes[t], split_aspect, src) for t in (top, bottom)]
        return _Span(rs, re_, "split", [top, bottom], why, zooms)

    if can_split:
        ta, tb = pair
        switches = sum(1 for x, y in itertools.pairwise(speakers) if x != y)
        alternate = {ta, tb} <= set(speakers) and switches >= 2
        far = not _fits_one_window([boxes[ta], boxes[tb]], crop_ww)
        if far and (alternate or policy == "split"):
            why = "two speakers alternate" if alternate else "split layout requested"
            return [split_span(s0, s1, f"{why}, too far apart")]
    if (
        policy == "auto"
        and span.shot_type == "wide"
        and len(primary) >= 2
        and not _fits_one_window(list(boxes.values()), crop_ww)
        and not inp.speaker_tracks
        and all(s.active_track is None for s in samples)
    ):
        return [_Span(s0, s1, "fit", [], "wide shot without an identifiable speaker")]
    if len(primary) == 2 and len(set(speakers)) <= 1 and policy != "split":
        ta, tb = primary
        if _fits_one_window([boxes[ta], boxes[tb]], crop_ww):
            return [_Span(s0, s1, "crop", [ta, tb], "both faces fit one crop")]

    def group_span(rs: float, re_: float) -> _Span:
        if len(primary) >= 2 and not group_too_wide:
            return _Span(rs, re_, "crop", sorted(primary), "off-screen speaker: group crop")
        if can_split and len(primary) == 2:
            return split_span(rs, re_, "off-screen speaker: show both listeners")
        if policy == "auto" and len(primary) >= 2:
            return _Span(rs, re_, "fit", [], "off-screen speaker: show everyone")
        hold = [primary[0]] if primary else []
        return _Span(rs, re_, "crop", hold, "off-screen speaker: hold on main face")

    inv = {tid: label for label, tid in inp.speaker_tracks.items()}
    return [
        group_span(rs, re_)
        if tid == GROUP
        else _Span(rs, re_, "crop", [tid], f"speaker {inv.get(tid, '?')} (track {tid})")
        for rs, re_, tid in runs
    ]


def _split_zoom(box: Rect, aspect: float, src: tuple[int, int]) -> float:
    _, bh = base_window(src[0], src[1], aspect)
    want_h = box[3] / SPLIT_FACE_SHARE
    return round(min(SPLIT_MAX_ZOOM, max(1.0, bh / max(1e-6, want_h))), 3)


def _shot_spans(inp: PlanInputs, min_len: float) -> list[ShotSpan]:
    spans = [s for s in inp.shots if s.end > s.start]
    if not spans:
        return [ShotSpan(0.0, inp.duration, None)]
    spans = sorted(spans, key=lambda s: s.start)
    fixed: list[ShotSpan] = []
    cursor = 0.0
    for s in spans:
        if s.start > cursor + 1e-6:
            fixed.append(ShotSpan(cursor, s.start, s.shot_type))
        fixed.append(ShotSpan(max(cursor, s.start), min(inp.duration, s.end), s.shot_type))
        cursor = min(inp.duration, s.end)
    if cursor < inp.duration - 1e-6:
        fixed.append(ShotSpan(cursor, inp.duration, fixed[-1].shot_type if fixed else None))
    fixed = [s for s in fixed if s.end - s.start > 1e-6]
    # Absorb short shots into the longer neighbour; the longer part decides the shot type.
    while len(fixed) > 1:
        i = min(range(len(fixed)), key=lambda k: (fixed[k].end - fixed[k].start, k))
        cur = fixed[i]
        if cur.end - cur.start >= min_len:
            break
        left = fixed[i - 1] if i > 0 else None
        right = fixed[i + 1] if i + 1 < len(fixed) else None
        if left and (not right or left.end - left.start >= right.end - right.start):
            fixed[i - 1 : i + 1] = [ShotSpan(left.start, cur.end, left.shot_type)]
        else:
            assert right is not None
            fixed[i : i + 2] = [ShotSpan(cur.start, right.end, right.shot_type)]
    return fixed


def _merge_spans(spans: list[_Span], min_len: float) -> list[_Span]:
    """Absorb layout segments shorter than ``min_len`` (anti-flicker)."""
    spans = list(spans)
    while len(spans) > 1:
        i = min(range(len(spans)), key=lambda k: (spans[k].end - spans[k].start, k))
        cur = spans[i]
        if cur.end - cur.start >= min_len:
            break
        left = spans[i - 1] if i > 0 else None
        right = spans[i + 1] if i + 1 < len(spans) else None
        if left and (not right or left.end - left.start >= right.end - right.start):
            left.end = cur.end
            del spans[i]
        else:
            assert right is not None
            right.start = cur.start
            del spans[i]
    out: list[_Span] = []
    for s in spans:
        prev = out[-1] if out else None
        if prev and prev.layout == s.layout and prev.tracks == s.tracks:
            prev.end = s.end
        else:
            out.append(s)
    return out


# ---------------------------------------------------------------- camera paths


@dataclass(frozen=True)
class PathGeom:
    src_w: int
    src_h: int
    aspect: float
    zoom: float = 1.0

    @property
    def size(self) -> tuple[float, float]:
        return window_size(self.src_w, self.src_h, self.aspect, self.zoom)


def _target(boxes: Sequence[Rect], wh: float, headroom: float) -> tuple[float, float]:
    u = _union(boxes)
    eye = u[1] + 0.4 * u[3]
    return u[0] + u[2] / 2, eye + headroom * wh


def _contain(cx: float, cy: float, box: Rect, ww: float, wh: float) -> tuple[float, float]:
    """Smallest move of the window center that keeps ``box`` fully inside (with margin)."""
    bx, by, bw, bh = box
    if bw + 2 * FACE_MARGIN <= ww:
        if bx - FACE_MARGIN < cx - ww / 2:
            cx = bx - FACE_MARGIN + ww / 2
        elif bx + bw + FACE_MARGIN > cx + ww / 2:
            cx = bx + bw + FACE_MARGIN - ww / 2
    else:
        cx = bx + bw / 2
    if bh + 2 * FACE_MARGIN <= wh:
        if by - FACE_MARGIN < cy - wh / 2:
            cy = by - FACE_MARGIN + wh / 2
        elif by + bh + FACE_MARGIN > cy + wh / 2:
            cy = by + bh + FACE_MARGIN - wh / 2
    else:
        cy = by + bh / 2
    return cx, cy


def track_targets(
    samples: Sequence[FrameSample], tracks: Sequence[int], wh: float, headroom: float
) -> list[tuple[float, tuple[float, float] | None, Rect | None]]:
    """(t, desired center or None, subject box or None) per sample."""
    wanted = set(tracks)
    out: list[tuple[float, tuple[float, float] | None, Rect | None]] = []
    for s in samples:
        boxes = [_box(f) for f in s.faces if f.track in wanted]
        if boxes:
            out.append((s.t, _target(boxes, wh, headroom), _union(boxes)))
        else:
            out.append((s.t, None, None))
    return out


def smooth_path(
    targets: Sequence[tuple[float, tuple[float, float] | None, Rect | None]],
    geom: PathGeom,
    tc: TrackingConfig,
    start: float,
    end: float,
    *,
    cuts_allowed: bool = True,
) -> tuple[list[tuple[float, float, float]], list[float]]:
    """Dead-zone / smoothing / speed-limited camera centers at each target time.

    The subject's face box is kept inside the window (overriding the speed limit) except
    while the subject is "far" (beyond ``jump_dist``): with ``cuts_allowed`` the camera
    holds until the jump persists ``JUMP_PERSIST_S`` and is then reported (the caller cuts
    there); without, the camera pans toward it at ``max_speed``.

    Returns ``(points, jumps)``: points ``(t, cx, cy)`` incl. the segment ends."""
    ww, wh = geom.size
    known = [(t, c, b) for t, c, b in targets if c is not None]
    if not known:
        cx, cy = clamp_center(0.5, 0.5, ww, wh)
        return [(start, cx, cy), (end, cx, cy)], []
    first_c = known[0][1]
    assert first_c is not None
    cx, cy = clamp_center(first_c[0], first_c[1], ww, wh)
    if known[0][2] is not None:
        cx, cy = clamp_center(*_contain(cx, cy, known[0][2], ww, wh), ww, wh)
    moving = [False, False]
    last_t = start
    tgt = (cx, cy)
    box: Rect | None = None
    points: list[tuple[float, float, float]] = [(start, cx, cy)]
    jumps: list[float] = []
    far_since: float | None = None
    jump_dist = max(0.2, 0.5 * ww)
    for t, c, b in targets:
        if t < start or t > end:
            continue
        if c is not None:
            tgt, box = c, b
        dt = max(0.0, t - last_t)
        last_t = t
        far = c is not None and math.hypot(tgt[0] - cx, tgt[1] - cy) > jump_dist
        if far and cuts_allowed:
            if far_since is None:
                far_since = t
            if t - far_since >= JUMP_PERSIST_S:
                jumps.append(far_since)
                far_since = None
                cx, cy = clamp_center(tgt[0], tgt[1], ww, wh)
                if box is not None:
                    cx, cy = clamp_center(*_contain(cx, cy, box, ww, wh), ww, wh)
            points.append((t, cx, cy))
            continue
        far_since = None
        alpha = 1.0 - math.exp(-dt / max(1e-3, tc.smoothing_s))
        max_step = tc.max_speed * dt
        cur = [cx, cy]
        for axis in (0, 1):
            d = tgt[axis] - cur[axis]
            if abs(d) > tc.dead_zone:
                moving[axis] = True
            elif abs(d) < tc.dead_zone * 0.25:
                moving[axis] = False
            if moving[axis]:
                step = math.copysign(max_step, d) if far else d * alpha
                cur[axis] += max(-max_step, min(max_step, step))
        cx, cy = clamp_center(cur[0], cur[1], ww, wh)
        if box is not None and c is not None and not far:
            cx, cy = clamp_center(*_contain(cx, cy, box, ww, wh), ww, wh)
        points.append((t, cx, cy))
    points.append((end, cx, cy))
    return points, jumps


def simplify(points: Sequence[tuple[float, float, float]], eps: float = 0.002) -> list[int]:
    """Ramer-Douglas-Peucker on (cx, cy) over time: indices of the keys to keep."""
    n = len(points)
    if n <= 2:
        return list(range(n))
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        ta, xa, ya = points[a]
        tb, xb, yb = points[b]
        worst, idx = 0.0, -1
        for i in range(a + 1, b):
            t, x, y = points[i]
            f = 0.0 if tb <= ta else (t - ta) / (tb - ta)
            dev = max(abs(x - (xa + (xb - xa) * f)), abs(y - (ya + (yb - ya) * f)))
            if dev > worst:
                worst, idx = dev, i
        if worst > eps and idx > 0:
            keep[idx] = True
            stack.append((a, idx))
            stack.append((idx, b))
    return [i for i, k in enumerate(keep) if k]


def build_path(
    samples: Sequence[FrameSample],
    tracks: Sequence[int],
    geom: PathGeom,
    tc: TrackingConfig,
    start: float,
    end: float,
    *,
    cuts_allowed: bool = False,
) -> tuple[list[CropKey], list[float]]:
    _ww, wh = geom.size
    seg_samples = [s for s in samples if start <= s.t <= end]
    targets = track_targets(seg_samples, tracks, wh, tc.headroom)
    points, jumps = smooth_path(targets, geom, tc, start, end, cuts_allowed=cuts_allowed)
    # Deduplicate identical timestamps (segment ends coinciding with samples).
    dedup: list[tuple[float, float, float]] = []
    for p in points:
        if dedup and abs(dedup[-1][0] - p[0]) < 1e-6:
            dedup[-1] = p
        else:
            dedup.append(p)
    keys = [
        CropKey(
            t=round(dedup[i][0], 4),
            cx=round(dedup[i][1], 5),
            cy=round(dedup[i][2], 5),
            zoom=geom.zoom,
        )
        for i in simplify(dedup)
    ]
    return keys, jumps


# ---------------------------------------------------------------- planning


SPLIT_DESTS = ((0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 0.5))


def plan_clip(
    clip_id: str,
    aspect: str,
    out_size: tuple[int, int],
    src_size: tuple[int, int],
    inp: PlanInputs,
    rc: RenderConfig,
    override: LayoutKind | None = None,
) -> FramingPlan:
    out_w, out_h = out_size
    src_w, src_h = src_size
    tc = rc.tracking
    duration = max(1e-3, inp.duration)
    min_len = min(MIN_SEGMENT_S, duration)
    policy = layout_policy(src_w, src_h, out_w, out_h, rc, override)
    crop_aspect = out_w / out_h
    split_aspect = out_w / (out_h / 2)
    crop_ww, _ = window_size(src_w, src_h, crop_aspect, 1.0)
    notes = list(inp.notes)
    if override is not None:
        notes.append(f"layout override from review: {override}")

    spans: list[_Span] = []
    for shot in _shot_spans(inp, min_len):
        spans.extend(_decide_span(inp, shot, policy, rc, crop_ww, split_aspect, src_size, min_len))
    spans = _merge_spans(spans, min_len)

    segments: list[LayoutSegment] = []
    for sp in spans:
        segments.extend(_materialize(sp, inp, src_size, out_size, tc, min_len))
    segments[0].start = 0.0
    segments[-1].end = round(duration, 4)
    for a, b in itertools.pairwise(segments):
        b.start = a.end
    coverage, measured = subject_coverage(segments, inp, src_size, out_size)
    if measured <= 0:
        notes.append("no on-screen active speaker during speech: coverage not measurable")
    method: Literal["face_track", "center", "preserve", "manual"]
    if override is not None:
        method = "manual"
    elif all(s.layout in ("fit", "full") for s in segments):
        method = "preserve"
    elif any(p.track is not None for s in segments for p in s.panels):
        method = "face_track"
    else:
        method = "center"
    return FramingPlan(
        clip_id=clip_id,
        aspect=aspect,
        width=out_w,
        height=out_h,
        method=method,
        segments=segments,
        subject_coverage=round(coverage, 4),
        notes=notes,
    )


def _materialize(
    sp: _Span,
    inp: PlanInputs,
    src: tuple[int, int],
    out: tuple[int, int],
    tc: TrackingConfig,
    min_len: float,
) -> list[LayoutSegment]:
    out_w, out_h = out
    if sp.layout in ("fit", "full"):
        return [LayoutSegment(start=sp.start, end=sp.end, layout=sp.layout, reason=sp.reason)]
    if sp.layout == "split":
        panels = []
        for track, zoom, dest in zip(sp.tracks, sp.zooms, SPLIT_DESTS, strict=True):
            geom = PathGeom(src[0], src[1], (dest[2] * out_w) / (dest[3] * out_h), zoom)
            keys, _ = build_path(inp.samples, [track], geom, tc, sp.start, sp.end)
            panels.append(Panel(path=keys, track=track, dest=dest))
        return [
            LayoutSegment(
                start=sp.start, end=sp.end, layout="split", panels=panels, reason=sp.reason
            )
        ]
    geom = PathGeom(src[0], src[1], out_w / out_h, 1.0)
    dest = (0.0, 0.0, 1.0, 1.0)
    single: int | None = sp.tracks[0] if len(sp.tracks) == 1 else None
    _, jumps = build_path(inp.samples, sp.tracks, geom, tc, sp.start, sp.end, cuts_allowed=True)
    cuts = _usable_cuts(jumps, sp.start, sp.end, min_len)
    if not cuts:
        keys, _ = build_path(inp.samples, sp.tracks, geom, tc, sp.start, sp.end)
        return [
            LayoutSegment(
                start=sp.start,
                end=sp.end,
                layout="crop",
                panels=[Panel(path=keys, track=single, dest=dest)],
                reason=sp.reason,
            )
        ]
    bounds = [sp.start, *cuts, sp.end]
    segs = []
    for a, b in itertools.pairwise(bounds):
        k, _ = build_path(inp.samples, sp.tracks, geom, tc, a, b)
        reason = sp.reason if a == sp.start else f"{sp.reason}; hard cut: subject moved far"
        segs.append(
            LayoutSegment(
                start=a,
                end=b,
                layout="crop",
                panels=[Panel(path=k, track=single, dest=dest)],
                reason=reason,
            )
        )
    return segs


def _usable_cuts(jumps: Sequence[float], start: float, end: float, min_len: float) -> list[float]:
    cuts: list[float] = []
    last = start
    for j in jumps:
        if j - last >= min_len and end - j >= min_len:
            cuts.append(j)
            last = j
    return cuts


def subject_coverage(
    segments: Sequence[LayoutSegment],
    inp: PlanInputs,
    src: tuple[int, int],
    out: tuple[int, int],
) -> tuple[float, float]:
    """(coverage, measured seconds): share of speech samples whose speaker face is visible."""
    plan_like = FramingPlan(
        clip_id="",
        aspect="",
        width=out[0],
        height=out[1],
        method="center",
        segments=list(segments),
        subject_coverage=0.0,
    )
    samples = inp.samples
    active = active_timeline(inp, samples)
    dt = _median([b.t - a.t for a, b in itertools.pairwise(samples)]) or 0.5
    inside = measured = 0.0
    for s, track in zip(samples, active, strict=True):
        if track is None or not 0.0 <= s.t < inp.duration:
            continue
        face = next((f for f in s.faces if f.track == track), None)
        if face is None:
            continue
        measured += dt
        seg = segment_at(plan_like, s.t)
        windows = visible_windows(seg, s.t, src[0], src[1], out[0], out[1])
        if any(box_inside(_box(face), w, margin=0.002) for w in windows):
            inside += dt
    return (inside / measured if measured > 0 else 1.0), measured


# ---------------------------------------------------------------- stage


def speech_regions(
    words: Sequence[SubtitleWord], offset: float, gap: float = 0.3
) -> list[SpeechRegion]:
    regions: list[SpeechRegion] = []
    for w in words:
        s, e = offset + w.start, offset + max(w.end, w.start)
        if regions and s - regions[-1].end <= gap:
            regions[-1] = SpeechRegion(start=regions[-1].start, end=max(regions[-1].end, e))
        else:
            regions.append(SpeechRegion(start=s, end=e))
    return regions


def clip_shots(clip: ClipEDL, scenes: SceneAnalysis, visual: VisualAnalysis) -> list[ShotSpan]:
    shot_type = {s.scene: s.shot_type for s in visual.shots}
    out: list[ShotSpan] = []
    for sc in scenes.scenes:
        a, b = max(sc.start, clip.start), min(sc.end, clip.end)
        if b > a:
            out.append(ShotSpan(a - clip.start, b - clip.start, shot_type.get(sc.i)))
    return out


def _relative(samples: Sequence[FrameSample], offset: float, duration: float) -> list[FrameSample]:
    out = []
    for s in samples:
        t = s.t - offset
        if -0.5 <= t <= duration + 0.5:
            out.append(s.model_copy(update={"t": round(t, 4)}))
    return out


def gather_inputs(
    ctx: RunContext,
    clip: ClipEDL,
    visual: VisualAnalysis,
    scenes: SceneAnalysis,
    use_dense: bool,
) -> PlanInputs:
    duration = clip.end - clip.start
    notes: list[str] = []
    face_source: FaceSource
    samples: list[FrameSample] | None = None
    if use_dense:
        try:
            dense = analyze_span(
                find_tools(ctx.cfg.tools),
                ctx.cfg.vision,
                ctx.cfg.models_dir,
                Path(ctx.source.path),
                start=clip.start,
                end=clip.end,
                fps=ctx.cfg.vision.dense_fps,
                speech=speech_regions(clip.words, clip.start),
            )
            samples = _relative(dense, clip.start, duration)
            face_source = "dense"
            notes.append(f"dense face analysis at {ctx.cfg.vision.dense_fps:g} fps")
        except ClipperError as exc:
            notes.append(f"dense face analysis failed ({exc}); using sparse samples")
            log.warning("dense analysis failed for %s: %s", clip.clip_id, exc)
    else:
        notes.append("dense face analysis disabled (vision.dense_fps=0); using sparse samples")
    speaker_tracks: dict[str, int] = {}
    if samples is None:
        samples = _relative(
            [s for s in visual.samples if clip.start - 0.5 <= s.t <= clip.end + 0.5],
            clip.start,
            duration,
        )
        face_source = "sparse" if visual.samples else "none"
        if face_source == "sparse":
            notes.append(f"sparse visual samples at {visual.sample_fps:g} fps")
        # Global track ids: reuse the visual stage's / EDL's speaker -> face mapping.
        for t in visual.tracks:
            if t.speaker:
                speaker_tracks.setdefault(t.speaker, t.id)
        for sp in clip.speakers:
            if sp.face_track is not None:
                speaker_tracks[sp.label] = sp.face_track
    if not speaker_tracks:
        speaker_tracks = map_speakers(samples, clip.words)
    if not samples:
        face_source = "none"
        notes.append("no face samples in clip span")
    return PlanInputs(
        duration=duration,
        samples=sorted(samples, key=lambda s: s.t),
        shots=clip_shots(clip, scenes, visual),
        words=sorted(clip.words, key=lambda w: (w.start, w.end)),
        speaker_tracks=speaker_tracks,
        face_source=face_source,
        notes=notes,
    )


def render_clips(ctx: RunContext, edl: EDL) -> list[ClipEDL]:
    """Clips the renderer will produce (non-rejected; approved only when required)."""
    if ctx.cfg.review.require_approval:
        return [c for c in edl.clips if c.status == "approved"]
    return [c for c in edl.clips if c.status != "rejected"]


def layout_overrides(ctx: RunContext) -> dict[str, dict[str, LayoutKind]]:
    if ctx.job_id is None:
        return {}
    review = ctx.ws.load_review(ctx.job_id)
    return {cid: dict(r.layouts) for cid, r in sorted(review.clips.items()) if r.layouts}


class FramingStage(Stage):
    name = "framing"
    version = "2"
    scope = "job"
    deps = ("edl", "visual", "scenes", "ingest")
    description = "plan speaker-aware crops / splits / fits per clip and aspect"

    def config_slice(self, ctx: RunContext) -> Any:
        rc = ctx.cfg.render
        return {
            "aspects": rc.aspects,
            "sizes": {a: list(rc.sizes[a]) for a in rc.aspects},
            "portrait_layout": rc.portrait_layout,
            "landscape_layout": rc.landscape_layout,
            "allow_split": rc.allow_split,
            "tracking": rc.tracking,
            "require_approval": ctx.cfg.review.require_approval,
            "vision": ctx.cfg.vision,
            "dense": ANALYZER_VERSION if ctx.cfg.vision.dense_fps > 0 else None,
            "overrides": layout_overrides(ctx),
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        cfg: AppConfig = ctx.cfg
        edl = inputs["edl"].load("edl.json", EDL)
        visual = inputs["visual"].load("visual.json", VisualAnalysis)
        scenes = inputs["scenes"].load("scenes.json", SceneAnalysis)
        overrides = layout_overrides(ctx)
        use_dense = cfg.vision.dense_fps > 0
        src_size = (ctx.source.width, ctx.source.height)
        if src_size[0] <= 0 or src_size[1] <= 0:
            raise ClipperError(f"source {ctx.source.path} has no video stream to frame")
        plans: list[FramingPlan] = []
        layouts: Counter[str] = Counter()
        for clip in render_clips(ctx, edl):
            inp = gather_inputs(ctx, clip, visual, scenes, use_dense)
            for aspect in cfg.render.aspects:
                override = overrides.get(clip.clip_id, {}).get(aspect)
                plan = plan_clip(
                    clip.clip_id,
                    aspect,
                    cfg.render.sizes[aspect],
                    src_size,
                    inp,
                    cfg.render,
                    override,
                )
                plans.append(plan)
                for seg in plan.segments:
                    layouts[seg.layout] += 1
                log.info(
                    "framing %s %s: %s coverage=%.2f",
                    clip.clip_id,
                    aspect,
                    ",".join(f"{s.layout}[{s.start:.1f}-{s.end:.1f}]" for s in plan.segments),
                    plan.subject_coverage,
                )
        write_model(out_dir / FRAMING_FILE, FramingSet(plans=plans))
        coverages = [p.subject_coverage for p in plans]
        return {
            "plans": len(plans),
            "layouts": dict(layouts),
            "min_subject_coverage": round(min(coverages), 4) if coverages else None,
            "dense": use_dense,
        }
