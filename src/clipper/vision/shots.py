"""Per-scene shot composition: face count, face size, screen/slide likelihood, motion."""

from __future__ import annotations

import bisect
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from clipper.schemas.visual import FrameSample, Scene, ShotInfo, ShotType

SCREEN_WIDTH = 320  # screen-score analysis width (text strokes survive at this size)
MOTION_SIZE = (64, 36)

CLOSEUP_H = 0.35
MEDIUM_H = 0.12
SCREEN_MIN = 0.5
SCREEN_MAX_FACE_H = 0.15
FACES_PRESENT_SHARE = 0.25


@dataclass(frozen=True, slots=True)
class FrameStats:
    """Compact per-sample pixel statistics (kept instead of frames)."""

    t: float
    screen: float
    motion: float | None  # vs previous sample of the same scene; None at scene starts


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def screen_score(frame_bgr: np.ndarray) -> float:
    """0..1 likelihood that a frame is slides / screen share / text-heavy graphics.

    Such frames have large perfectly flat areas (backgrounds) and crisp, line-organised edges
    (text). Camera footage has sensor noise and texture almost everywhere, so ``flat`` is low.
    """
    h, w = frame_bgr.shape[:2]
    sh = max(16, round(h * SCREEN_WIDTH / max(1, w)))
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (SCREEN_WIDTH, sh), interpolation=cv2.INTER_AREA)
    bh, bw = sh // 16 * 16, SCREEN_WIDTH // 16 * 16
    blocks = gray[:bh, :bw].astype(np.float32).reshape(bh // 16, 16, bw // 16, 16)
    flat = float((blocks.std(axis=(1, 3)) < 4.0).mean())
    edges = cv2.Canny(gray, 80, 160)
    edge_density = float(np.count_nonzero(edges)) / edges.size
    # Text lines: merge glyph edges horizontally, count wide-and-short components.
    merged = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    lines = 0
    for i in range(1, n):
        cw, ch = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if cw >= 3 * ch and ch <= 0.12 * sh and cw >= 0.05 * SCREEN_WIDTH:
            lines += 1
    flat_term = _clip01((flat - 0.35) / 0.35)
    edge_term = _clip01(edge_density / 0.015)
    text_term = _clip01(lines / 4.0)
    return round(flat_term * (0.4 * edge_term + 0.6 * text_term), 4)


def motion_thumb(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, MOTION_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0)


def motion_between(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two motion thumbnails, 0..1."""
    return round(float(cv2.absdiff(a, b).mean()) / 255.0, 5)


def classify_shot(face_count: int, face_h: float, screen: float) -> ShotType:
    """``face_h`` = typical (median) height of the largest face in the scene's samples."""
    if screen >= SCREEN_MIN and (face_count == 0 or face_h < SCREEN_MAX_FACE_H):
        return "screen"
    if face_count == 0:
        return "empty"
    if face_count >= 2:
        return "multi"
    if face_h > CLOSEUP_H:
        return "closeup"
    if face_h >= MEDIUM_H:
        return "medium"
    return "wide"


def summarize_shots(
    scenes: Sequence[Scene], samples: Sequence[FrameSample], stats: Sequence[FrameStats]
) -> list[ShotInfo]:
    """One ShotInfo per scene. Scenes shorter than the sample interval borrow the sample
    nearest to their midpoint so every scene is described."""
    times = [s.t for s in samples]
    out: list[ShotInfo] = []
    for sc in scenes:
        lo = bisect.bisect_left(times, sc.start)
        hi = bisect.bisect_left(times, sc.end)
        idx = list(range(lo, hi))
        if not idx and samples:
            mid = (sc.start + sc.end) / 2
            j = bisect.bisect_left(times, mid)
            cands = [k for k in (j - 1, j) if 0 <= k < len(samples)]
            idx = [min(cands, key=lambda k: abs(times[k] - mid))]
        counts: list[int] = []
        largest: list[float] = []
        tracks: set[int] = set()
        screens: list[float] = []
        motions: list[float] = []
        for k in idx:
            faces = samples[k].faces
            counts.append(len(faces))
            largest.append(max((f.h for f in faces), default=0.0))
            tracks.update(f.track for f in faces if f.track >= 0)
            screens.append(stats[k].screen)
            m = stats[k].motion
            if m is not None and k > lo:
                motions.append(m)
        if counts:
            # Mode; ties resolved towards fewer faces (conservative).
            freq = Counter(counts)
            face_count = min(freq, key=lambda c: (-freq[c], c))
            # Small/distant faces flicker in and out of detection: a scene where faces are seen
            # in >= FACES_PRESENT_SHARE of samples is typed by its usual non-zero face count.
            nonzero = Counter(c for c in counts if c > 0)
            shown = face_count
            if shown == 0 and sum(nonzero.values()) >= FACES_PRESENT_SHARE * len(counts):
                shown = min(nonzero, key=lambda c: (-nonzero[c], c))
            with_faces = sorted(h for h in largest if h > 0)
            typical_h = with_faces[len(with_faces) // 2] if with_faces else 0.0
            screen = float(np.median(screens))
        else:
            face_count, shown, typical_h, screen = 0, 0, 0.0, 0.0
        out.append(
            ShotInfo(
                scene=sc.i,
                shot_type=classify_shot(shown, typical_h, screen),
                face_count=face_count,
                max_face_h=round(max(largest, default=0.0), 4),
                screen_score=round(screen, 4),
                motion=round(float(np.mean(motions)) if motions else 0.0, 5),
                tracks=sorted(tracks),
            )
        )
    return out
