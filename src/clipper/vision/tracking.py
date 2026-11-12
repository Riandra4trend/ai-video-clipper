"""Deterministic multi-face tracking over sampled frames.

Association is greedy on a combined score (IoU + size-normalized centre distance + size
similarity) against a constant-velocity prediction. Tracks survive gaps up to ``max_gap``
seconds (missed detections, brief occlusion) and are split at scene cuts unless the new
detection overlaps the old position strongly (same static camera framing on both sides of a
false/soft cut). Cost is O(tracks x faces) per frame; both are tiny.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from clipper.schemas.visual import FaceTrack, FrameSample


class BoxLike(Protocol):
    @property
    def x(self) -> float: ...
    @property
    def y(self) -> float: ...
    @property
    def w(self) -> float: ...
    @property
    def h(self) -> float: ...


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    id: int
    t: float
    cx: float
    cy: float
    w: float
    h: float
    scene: int
    vx: float = 0.0
    vy: float = 0.0
    n: int = 1

    def predict(self, t: float) -> tuple[float, float, float, float]:
        dt = min(max(0.0, t - self.t), 1.0)
        cx = self.cx + self.vx * dt
        cy = self.cy + self.vy * dt
        return cx - self.w / 2, cy - self.h / 2, self.w, self.h


class FaceTracker:
    """Streaming tracker: call :meth:`update` once per sampled frame in time order."""

    def __init__(
        self,
        *,
        max_gap: float = 1.0,
        gate: float = 1.5,
        min_size_ratio: float = 0.5,
        cut_min_iou: float = 0.5,
        cut_min_size_ratio: float = 0.7,
    ) -> None:
        self.max_gap = max_gap
        self.gate = gate
        self.min_size_ratio = min_size_ratio
        self.cut_min_iou = cut_min_iou
        self.cut_min_size_ratio = cut_min_size_ratio
        self._tracks: list[_Track] = []
        self._next_id = 0

    def _score(
        self, tr: _Track, box: tuple[float, float, float, float], t: float, scene: int
    ) -> float | None:
        px, py, pw, ph = tr.predict(t)
        bx, by, bw, bh = box
        size_ratio = min(ph, bh) / max(ph, bh, 1e-9)
        overlap = iou((px, py, pw, ph), box)
        # Across a cut only a near-identical framing continues the track.
        if scene != tr.scene and (
            overlap < self.cut_min_iou or size_ratio < self.cut_min_size_ratio
        ):
            return None
        if size_ratio < self.min_size_ratio:
            return None
        dx = (bx + bw / 2 - (px + pw / 2)) / max(pw, bw, 1e-9)
        dy = (by + bh / 2 - (py + ph / 2)) / max(ph, bh, 1e-9)
        dist = math.hypot(dx, dy)
        if dist > self.gate:
            return None
        return 0.4 * overlap + 0.4 * (1.0 - dist / self.gate) + 0.2 * size_ratio

    def update(self, t: float, faces: Sequence[BoxLike], scene: int = 0) -> list[int]:
        """Track id for each face (same order as ``faces``)."""
        self._tracks = [tr for tr in self._tracks if t - tr.t <= self.max_gap + 1e-6]
        boxes = [(f.x, f.y, f.w, f.h) for f in faces]
        pairs: list[tuple[float, int, int]] = []
        for tr in self._tracks:
            for di, box in enumerate(boxes):
                s = self._score(tr, box, t, scene)
                if s is not None:
                    pairs.append((-s, tr.id, di))
        # Deterministic greedy: best score first; ties by older track then detection order.
        pairs.sort()
        by_id = {tr.id: tr for tr in self._tracks}
        assigned: list[int] = [-1] * len(boxes)
        used_tracks: set[int] = set()
        for _, tid, di in pairs:
            if tid in used_tracks or assigned[di] != -1:
                continue
            used_tracks.add(tid)
            assigned[di] = tid
            self._advance(by_id[tid], boxes[di], t, scene)
        for di, box in enumerate(boxes):
            if assigned[di] == -1:
                bx, by, bw, bh = box
                tr = _Track(self._next_id, t, bx + bw / 2, by + bh / 2, bw, bh, scene)
                self._next_id += 1
                self._tracks.append(tr)
                assigned[di] = tr.id
        return assigned

    @staticmethod
    def _advance(tr: _Track, box: tuple[float, float, float, float], t: float, scene: int) -> None:
        bx, by, bw, bh = box
        cx, cy = bx + bw / 2, by + bh / 2
        dt = t - tr.t
        if dt > 1e-6 and scene == tr.scene:
            tr.vx = 0.5 * tr.vx + 0.5 * (cx - tr.cx) / dt
            tr.vy = 0.5 * tr.vy + 0.5 * (cy - tr.cy) / dt
        else:
            tr.vx = tr.vy = 0.0
        # Light geometric smoothing of size (detector jitter), centre follows the detection.
        tr.w = 0.5 * tr.w + 0.5 * bw
        tr.h = 0.5 * tr.h + 0.5 * bh
        tr.cx, tr.cy, tr.t, tr.scene = cx, cy, t, scene
        tr.n += 1


def prune_and_renumber(samples: list[FrameSample], min_obs: int) -> None:
    """Untrack (-1) faces of tracks with fewer than ``min_obs`` observations (one-off false
    positives) and renumber surviving tracks 0..n-1 in order of first appearance. In place."""
    counts: dict[int, int] = {}
    for s in samples:
        for f in s.faces:
            if f.track >= 0:
                counts[f.track] = counts.get(f.track, 0) + 1
    remap: dict[int, int] = {}
    for s in samples:
        for f in s.faces:
            if f.track < 0:
                continue
            if counts[f.track] < min_obs:
                f.track = -1
                continue
            if f.track not in remap:
                remap[f.track] = len(remap)
            f.track = remap[f.track]
        if s.active_track is not None:
            s.active_track = remap.get(s.active_track)


def build_tracks(samples: Sequence[FrameSample]) -> list[FaceTrack]:
    """Per-track summaries; ``speaking_score`` = share of observations where it was active."""
    acc: dict[int, list[float]] = {}  # id -> [start, end, n, cx, cy, w, h, speaking]
    for s in samples:
        for f in s.faces:
            if f.track < 0:
                continue
            a = acc.get(f.track)
            if a is None:
                a = acc[f.track] = [s.t, s.t, 0, 0.0, 0.0, 0.0, 0.0, 0.0]
            a[1] = s.t
            a[2] += 1
            a[3] += f.cx
            a[4] += f.cy
            a[5] += f.w
            a[6] += f.h
            if s.active_track == f.track:
                a[7] += 1
    out = []
    for tid in sorted(acc):
        start, end, n, cx, cy, w, h, speaking = acc[tid]
        out.append(
            FaceTrack(
                id=tid,
                start=round(start, 3),
                end=round(end, 3),
                n_obs=int(n),
                cx=round(cx / n, 4),
                cy=round(cy / n, 4),
                w=round(w / n, 4),
                h=round(h / n, 4),
                speaking_score=round(speaking / n, 4),
            )
        )
    return out
