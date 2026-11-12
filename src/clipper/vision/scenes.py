"""Scene (shot) detection with PySceneDetect + representative keyframes.

Throughput vs accuracy (measured on the 1280x720 59.94 fps sample, Ryzen 9 4900H):
H.264 decoding dominates: full-rate decode + downscale to 256 px takes ~60 s for the 21.4 min
sample (~1300 fps); ``-hwaccel cuda`` / ``d3d11va`` were 1.5-2x slower here because of the
GPU->CPU copy of every frame. The detector costs ~0.8 ms per 256 px frame and runs in a
separate thread from the frame reader (``prefetch``), overlapping with ffmpeg decoding. So:

* frames are downscaled by ffmpeg to ``ANALYSIS_WIDTH`` (256 px, PySceneDetect's own
  auto-downscale target) before piping -> tiny pipe bandwidth and detector cost;
* the analysed frame rate is capped at ``MAX_ANALYSIS_FPS`` by keeping every k-th frame
  (k = ceil(fps / 30), exact on the source frame grid). A cut between two kept frames is
  reported at the first kept frame of the new shot, so the error is at most k-1 source frames:
  0-1 frame for 50/60 fps sources, exact for <= 30 fps. This halves the detector work for
  60 fps sources (~30 s of Python time saved on the 21 min sample, ~4.5 min on a 3 h one).
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from clipper.config import ScenesConfig
from clipper.errors import MediaError, StageError
from clipper.media.ffmpeg import Tools, find_tools, iter_frames, scaled_size
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.visual import Keyframe, Scene, SceneAnalysis
from clipper.storage.io import write_model
from clipper.vision.dense import prefetch

log = logging.getLogger(__name__)

SCENES_FILE = "scenes.json"
KEYFRAME_DIR = "keyframes"
ANALYSIS_WIDTH = 256
MAX_ANALYSIS_FPS = 30.0
KEYFRAME_CANDIDATES = 3  # frames examined around each keyframe time (sharpest wins)
KEYFRAME_SPACING = 0.1  # seconds between candidates
KEYFRAME_WORKERS = 4  # concurrent ffmpeg seek+decode processes
JPEG_QUALITY = 90


def analysis_rate(fps: float) -> tuple[float, int]:
    """(analysed fps, frame step k) with k = ceil(fps / MAX_ANALYSIS_FPS)."""
    if fps <= 0:
        return MAX_ANALYSIS_FPS, 1
    step = max(1, math.ceil(fps / MAX_ANALYSIS_FPS - 1e-6))
    return fps / step, step


def _make_detector(cfg: ScenesConfig) -> Any:
    from scenedetect import AdaptiveDetector, ContentDetector

    if cfg.detector == "adaptive":
        return AdaptiveDetector(adaptive_threshold=cfg.threshold, min_scene_len=cfg.min_scene_s)
    return ContentDetector(threshold=cfg.threshold, min_scene_len=cfg.min_scene_s)


@dataclass(frozen=True)
class CutDetection:
    cuts: list[float]
    frames: int
    analysis_fps: float
    seconds: float


def detect_cuts(
    tools: Tools,
    video: Path,
    *,
    fps: float,
    src_size: tuple[int, int],
    duration: float,
    cfg: ScenesConfig,
) -> CutDetection:
    """Hard-cut times (source seconds, ascending, strictly inside (0, duration))."""
    from scenedetect import FrameTimecode

    rate, _ = analysis_rate(fps)
    frac = Fraction(rate).limit_denominator(100000)
    size = scaled_size(*src_size, min(ANALYSIS_WIDTH, src_size[0]))
    detector = _make_detector(cfg)
    found: list[Any] = []
    n = 0
    t0 = time.perf_counter()
    frames = iter_frames(tools, video, start=0.0, duration=duration, fps=rate, size=size)
    for _, frame in prefetch(frames, depth=64):
        found.extend(detector.process_frame(FrameTimecode(n, fps=frac), frame))
        n += 1
        if n % 18000 == 0:
            log.info("scenes: %.0f / %.0f s analysed", n / rate, duration)
    if n:
        found.extend(detector.post_process(FrameTimecode(n - 1, fps=frac)))
    elapsed = time.perf_counter() - t0
    min_gap = max(cfg.min_scene_s, 0.0)
    cuts: list[float] = []
    for tc in sorted(found, key=lambda tc: tc.frame_num):
        t = round(tc.frame_num / rate, 4)
        if t <= 0.0 or t >= duration:
            continue
        if cuts and t - cuts[-1] < 1e-6:
            continue
        if duration - t < min_gap * 0.5:
            continue  # sliver at the very end (e.g. fade-out / encoder tail)
        cuts.append(t)
    return CutDetection(cuts=cuts, frames=n, analysis_fps=rate, seconds=elapsed)


def scenes_from_cuts(cuts: list[float], duration: float) -> list[Scene]:
    bounds = [0.0, *cuts, round(duration, 4)]
    return [Scene(i=i, start=a, end=b) for i, (a, b) in enumerate(itertools.pairwise(bounds))]


@dataclass(frozen=True)
class _KeyframeRequest:
    t: float
    scene: int
    lo: float  # candidates are clamped to [lo, hi]
    hi: float
    reason: str


def plan_keyframes(
    scenes: list[Scene], interval: float, frame_dur: float
) -> list[_KeyframeRequest]:
    """Mid-scene keyframe per scene + periodic ones every ``interval`` inside long scenes."""
    out: list[_KeyframeRequest] = []
    for sc in scenes:
        lo = sc.start + 2 * frame_dur
        hi = max(lo, sc.end - 2 * frame_dur)
        mid = (sc.start + sc.end) / 2
        out.append(_KeyframeRequest(mid, sc.i, lo, hi, "scene"))
        if interval > 0 and sc.end - sc.start > interval:
            k = 1
            while (t := sc.start + k * interval) < sc.end - 1.0:
                if abs(t - mid) > interval / 4:
                    out.append(_KeyframeRequest(t, sc.i, lo, hi, "periodic"))
                k += 1
    out.sort(key=lambda r: r.t)
    return out


def sharpness(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _extract_keyframe(
    tools: Tools, video: Path, req: _KeyframeRequest, size: tuple[int, int], out_dir: Path
) -> Keyframe | None:
    span = KEYFRAME_SPACING * (KEYFRAME_CANDIDATES - 1)
    start = min(max(req.t - span / 2, req.lo), max(req.lo, req.hi - span))
    best: tuple[float, float, np.ndarray] | None = None
    for t, frame in iter_frames(
        tools,
        video,
        start=start,
        duration=span + KEYFRAME_SPACING / 2,
        fps=1.0 / KEYFRAME_SPACING,
        size=size,
    ):
        s = sharpness(frame)
        if best is None or s > best[0]:
            best = (s, t, frame.copy())
    if best is None:
        return None
    s, t, frame = best
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise MediaError(f"JPEG encoding failed for keyframe at {t:.2f}s")
    rel = f"{KEYFRAME_DIR}/{round(t * 1000)}.jpg"
    (out_dir / rel).write_bytes(buf.tobytes())
    return Keyframe(
        t=round(t, 3),
        scene=req.scene,
        path=rel,
        width=size[0],
        height=size[1],
        sharpness=round(s, 2),
        reason="scene" if req.reason == "scene" else "periodic",
    )


def extract_keyframes(
    tools: Tools,
    video: Path,
    scenes: list[Scene],
    *,
    src_size: tuple[int, int],
    fps: float,
    cfg: ScenesConfig,
    out_dir: Path,
) -> list[Keyframe]:
    (out_dir / KEYFRAME_DIR).mkdir(parents=True, exist_ok=True)
    size = scaled_size(*src_size, min(cfg.keyframe_width, src_size[0]))
    frame_dur = 1.0 / fps if fps > 0 else 0.04
    reqs = plan_keyframes(scenes, cfg.keyframe_interval_s, frame_dur)
    with ThreadPoolExecutor(max_workers=KEYFRAME_WORKERS) as pool:
        results = list(pool.map(lambda r: _extract_keyframe(tools, video, r, size, out_dir), reqs))
    kfs = [k for k in results if k is not None]
    # Two requests can resolve to the same frame in very short scenes: keep one.
    seen: set[str] = set()
    unique = []
    for k in kfs:
        if k.path not in seen:
            seen.add(k.path)
            unique.append(k)
    return unique


class ScenesStage(Stage):
    name = "scenes"
    version = "1"
    scope = "source"
    deps = ("ingest",)
    description = "shot boundaries (PySceneDetect) and keyframes"

    def config_slice(self, ctx: RunContext) -> Any:
        c = ctx.cfg.scenes
        return {
            **c.model_dump(mode="json"),
            "analysis_width": ANALYSIS_WIDTH,
            "max_analysis_fps": MAX_ANALYSIS_FPS,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        src = ctx.source
        if src.video is None:
            raise StageError(self.name, f"{src.path} has no video stream; scenes need video")
        tools = find_tools(ctx.cfg.tools)
        video = Path(src.path)
        size = (src.width, src.height)
        det = detect_cuts(
            tools, video, fps=src.fps, src_size=size, duration=src.duration, cfg=ctx.cfg.scenes
        )
        scenes = scenes_from_cuts(det.cuts, src.duration)
        t0 = time.perf_counter()
        keyframes = extract_keyframes(
            tools, video, scenes, src_size=size, fps=src.fps, cfg=ctx.cfg.scenes, out_dir=out_dir
        )
        kf_s = time.perf_counter() - t0
        write_model(
            out_dir / SCENES_FILE,
            SceneAnalysis(
                detector=ctx.cfg.scenes.detector,
                threshold=ctx.cfg.scenes.threshold,
                scenes=scenes,
                keyframes=keyframes,
            ),
        )
        log.info(
            "scenes: %d scenes, %d keyframes (detect %.1fs, keyframes %.1fs)",
            len(scenes),
            len(keyframes),
            det.seconds,
            kf_s,
        )
        return {
            "scenes": len(scenes),
            "keyframes": len(keyframes),
            "analysis_fps": round(det.analysis_fps, 3),
            "frames_analysed": det.frames,
            "detect_s": round(det.seconds, 2),
            "keyframes_s": round(kf_s, 2),
        }
