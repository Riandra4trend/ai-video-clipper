"""Crop-window geometry and per-frame compositing (crop / split / fit / full).

Geometry is shared by the framing planner (to measure what will be visible) and the
renderer (to produce the pixels), so both always agree on the visible region.

Windows are normalized rectangles ``(x, y, w, h)`` in the source display frame.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from clipper.schemas.edl import CropKey, FramingPlan, LayoutSegment, Panel

Rect = tuple[float, float, float, float]

SPLIT_GAP_PX = 6
"""Height of the dark separator drawn between split panels."""


def base_window(src_w: int, src_h: int, panel_aspect: float) -> tuple[float, float]:
    """Normalized (w, h) of the largest window with ``panel_aspect`` (px w/h) inside the source."""
    win_w_px = min(float(src_w), src_h * panel_aspect)
    win_h_px = win_w_px / panel_aspect
    return win_w_px / src_w, win_h_px / src_h


def window_size(src_w: int, src_h: int, panel_aspect: float, zoom: float) -> tuple[float, float]:
    bw, bh = base_window(src_w, src_h, panel_aspect)
    z = max(1.0, zoom)
    return bw / z, bh / z


def clamp_center(cx: float, cy: float, ww: float, wh: float) -> tuple[float, float]:
    """Move a window center so the window stays inside [0, 1] x [0, 1]."""
    cx = min(max(cx, ww / 2), 1.0 - ww / 2)
    cy = min(max(cy, wh / 2), 1.0 - wh / 2)
    return cx, cy


def window_rect(key: CropKey, src_w: int, src_h: int, panel_aspect: float) -> Rect:
    ww, wh = window_size(src_w, src_h, panel_aspect, key.zoom)
    cx, cy = clamp_center(key.cx, key.cy, ww, wh)
    return cx - ww / 2, cy - wh / 2, ww, wh


def interpolate_path(path: Sequence[CropKey], t: float) -> CropKey:
    """Linear interpolation of crop keys at clip time ``t`` (held constant outside the keys)."""
    if not path:
        return CropKey(t=t, cx=0.5, cy=0.5, zoom=1.0)
    if t <= path[0].t:
        return path[0]
    if t >= path[-1].t:
        return path[-1]
    times = [k.t for k in path]
    i = bisect.bisect_right(times, t)
    a, b = path[i - 1], path[i]
    span = b.t - a.t
    f = 0.0 if span <= 0 else (t - a.t) / span
    return CropKey(
        t=t,
        cx=a.cx + (b.cx - a.cx) * f,
        cy=a.cy + (b.cy - a.cy) * f,
        zoom=a.zoom + (b.zoom - a.zoom) * f,
    )


def panel_aspect(panel: Panel, out_w: int, out_h: int) -> float:
    _, _, dw, dh = panel.dest
    return (dw * out_w) / max(1e-9, dh * out_h)


def fill_window(src_w: int, src_h: int, out_w: int, out_h: int) -> Rect:
    """Centered window with the output aspect covering the frame (``full`` layout)."""
    ww, wh = base_window(src_w, src_h, out_w / out_h)
    return (1 - ww) / 2, (1 - wh) / 2, ww, wh


def visible_windows(
    segment: LayoutSegment, t: float, src_w: int, src_h: int, out_w: int, out_h: int
) -> list[Rect]:
    """Source regions visible in the output at clip time ``t`` for one layout segment."""
    if segment.layout == "fit":
        return [(0.0, 0.0, 1.0, 1.0)]
    if segment.layout == "full":
        return [fill_window(src_w, src_h, out_w, out_h)]
    return [
        window_rect(interpolate_path(p.path, t), src_w, src_h, panel_aspect(p, out_w, out_h))
        for p in segment.panels
    ]


def segment_at(plan: FramingPlan, t: float) -> LayoutSegment:
    for seg in plan.segments:
        if t < seg.end:
            return seg
    return plan.segments[-1]


def box_inside(box: Rect, window: Rect, margin: float = 0.0) -> bool:
    bx, by, bw, bh = box
    wx, wy, ww, wh = window
    return (
        bx >= wx - margin
        and by >= wy - margin
        and bx + bw <= wx + ww + margin
        and by + bh <= wy + wh + margin
    )


# ---------------------------------------------------------------- pixels


def _even_rect(x: float, y: float, w: float, h: float, out_w: int, out_h: int) -> tuple[int, ...]:
    x0, y0 = round(x * out_w), round(y * out_h)
    x1, y1 = round((x + w) * out_w), round((y + h) * out_h)
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


@dataclass
class Compositor:
    """Turns decoded source frames (BGR, display size) into output frames for one plan.

    Stateless per frame (safe to call from several threads). ``frame_dt`` is the output
    frame duration: a crop window identical one frame earlier is static and is scaled with
    a plain integer crop + resize; a moving window uses a sub-pixel affine warp so slow pans
    do not jitter by whole source pixels."""

    plan: FramingPlan
    src_w: int
    src_h: int
    background: str = "blur"
    frame_dt: float = 1 / 30

    def __post_init__(self) -> None:
        self.out_w = self.plan.width
        self.out_h = self.plan.height
        self._fit_geom = self._fit_geometry()

    def render(self, frame: np.ndarray, t: float) -> np.ndarray:
        seg = segment_at(self.plan, t)
        if seg.layout == "full":
            return self._full(frame)
        if seg.layout == "fit" or not seg.panels:
            return self._fit(frame)
        if len(seg.panels) == 1 and seg.panels[0].dest == (0.0, 0.0, 1.0, 1.0):
            return self._panel_image(frame, seg.panels[0], t, self.out_w, self.out_h)
        out = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)
        for panel in seg.panels:
            dx, dy, dw, dh = _even_rect(*panel.dest, self.out_w, self.out_h)
            out[dy : dy + dh, dx : dx + dw] = self._panel_image(frame, panel, t, dw, dh)
        for panel in seg.panels[1:]:
            y = round(panel.dest[1] * self.out_h)
            half = SPLIT_GAP_PX // 2
            out[max(0, y - half) : min(self.out_h, y + half)] = 16
        return out

    # ------------------------------------------------------------ layouts

    def _panel_image(
        self, frame: np.ndarray, panel: Panel, t: float, dw: int, dh: int
    ) -> np.ndarray:
        aspect = dw / dh
        wx, wy, ww, wh = window_rect(
            interpolate_path(panel.path, t), self.src_w, self.src_h, aspect
        )
        prev = window_rect(
            interpolate_path(panel.path, t - self.frame_dt), self.src_w, self.src_h, aspect
        )
        static = max(abs(a - b) for a, b in zip(prev, (wx, wy, ww, wh), strict=True)) < 1e-7
        sx = dw / (ww * self.src_w)
        sy = dh / (wh * self.src_h)
        if static or sx < 1.0:
            x0, y0 = round(wx * self.src_w), round(wy * self.src_h)
            x1 = min(self.src_w, max(x0 + 1, round((wx + ww) * self.src_w)))
            y1 = min(self.src_h, max(y0 + 1, round((wy + wh) * self.src_h)))
            interp = cv2.INTER_AREA if sx < 1.0 else cv2.INTER_CUBIC
            return cv2.resize(frame[y0:y1, x0:x1], (dw, dh), interpolation=interp)
        m = np.array(
            [[sx, 0.0, -wx * self.src_w * sx], [0.0, sy, -wy * self.src_h * sy]], dtype=np.float64
        )
        return cv2.warpAffine(
            frame, m, (dw, dh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )

    def _full(self, frame: np.ndarray) -> np.ndarray:
        x, y, w, h = fill_window(self.src_w, self.src_h, self.out_w, self.out_h)
        x0, y0 = round(x * self.src_w), round(y * self.src_h)
        x1, y1 = x0 + max(1, round(w * self.src_w)), y0 + max(1, round(h * self.src_h))
        crop = frame[y0:y1, x0:x1]
        interp = cv2.INTER_AREA if crop.shape[1] > self.out_w else cv2.INTER_CUBIC
        return cv2.resize(crop, (self.out_w, self.out_h), interpolation=interp)

    def _fit_geometry(self) -> tuple[int, int, int, int, int, int]:
        scale = min(self.out_w / self.src_w, self.out_h / self.src_h)
        fw = max(2, round(self.src_w * scale))
        fh = max(2, round(self.src_h * scale))
        fx, fy = (self.out_w - fw) // 2, (self.out_h - fh) // 2
        # Background: cover-crop computed on a small frame, blurred, then upscaled (cheap).
        bg_w = max(16, self.out_w // 8)
        bg_h = max(16, self.out_h // 8)
        return fx, fy, fw, fh, bg_w, bg_h

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        fx, fy, fw, fh, bg_w, bg_h = self._fit_geom
        if self.background == "blur":
            cx, cy, cw, ch = fill_window(self.src_w, self.src_h, self.out_w, self.out_h)
            x0, y0 = round(cx * self.src_w), round(cy * self.src_h)
            x1, y1 = x0 + max(1, round(cw * self.src_w)), y0 + max(1, round(ch * self.src_h))
            small = cv2.resize(frame[y0:y1, x0:x1], (bg_w, bg_h), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), sigmaX=max(2.0, bg_w / 40))
            small = (small.astype(np.uint16) * 140 // 255).astype(np.uint8)  # darken ~45 %
            out = cv2.resize(small, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        else:
            out = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)
        interp = cv2.INTER_AREA if fw < self.src_w else cv2.INTER_CUBIC
        out[fy : fy + fh, fx : fx + fw] = cv2.resize(frame, (fw, fh), interpolation=interp)
        return out
