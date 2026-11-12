"""Source-level visual analysis: sampled faces, tracks, active speaker, per-scene shots.

Frames are streamed from ffmpeg at ``vision.sample_fps``; only compact per-sample data
(face boxes, mouth values, two floats of pixel statistics) is kept, so memory stays bounded
for multi-hour sources (~2 fps x 3 h = 21600 samples of a few faces each).
"""

from __future__ import annotations

import bisect
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from clipper.errors import StageError
from clipper.media.ffmpeg import find_tools, iter_frames
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.transcript import VadResult
from clipper.schemas.visual import FrameSample, SceneAnalysis, VisualAnalysis
from clipper.storage.io import write_model
from clipper.vision.dense import (
    CROP_DECODE_WIDTH,
    MIN_TRACK_OBS,
    FrameAnalyzer,
    frame_sizes,
    prefetch,
)
from clipper.vision.faces import get_detector, get_mouth_estimator
from clipper.vision.shots import (
    FrameStats,
    motion_between,
    motion_thumb,
    screen_score,
    summarize_shots,
)
from clipper.vision.speaker import SpeakerParams, assign_active_speakers
from clipper.vision.tracking import build_tracks, prune_and_renumber

log = logging.getLogger(__name__)

VISUAL_FILE = "visual.json"


class VisualStage(Stage):
    name = "visual"
    version = "2"  # 2: ORT YuNet, mouth only with >= 2 faces near speech, |Δ jawOpen| activity
    scope = "source"
    deps = ("ingest", "scenes", "vad")
    description = "faces, tracks, active speaker, shot types"

    def config_slice(self, ctx: RunContext) -> Any:
        v = ctx.cfg.vision
        return {
            "sample_fps": v.sample_fps,
            "analysis_width": v.analysis_width,
            "detector": v.detector,
            "min_face_score": v.min_face_score,
            "mouth_activity": v.mouth_activity,
            "crop_decode_width": CROP_DECODE_WIDTH,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        src = ctx.source
        if src.video is None:
            raise StageError(self.name, f"{src.path} has no video stream")
        cfg = ctx.cfg.vision
        if cfg.sample_fps <= 0:
            raise StageError(self.name, "vision.sample_fps must be > 0")
        tools = find_tools(ctx.cfg.tools)
        scenes = inputs["scenes"].load("scenes.json", SceneAnalysis).scenes
        vad = inputs["vad"].load("vad.json", VadResult)
        scene_starts = [sc.start for sc in scenes]

        dec_size, det_size = frame_sizes(src.width, src.height, cfg.analysis_width)
        detector = get_detector(cfg, ctx.cfg.models_dir)
        mouth, why = get_mouth_estimator(cfg, ctx.cfg.models_dir)
        if mouth is None:
            log.warning("visual: %s", why)
        analyzer = FrameAnalyzer(detector, mouth, det_size)

        samples: list[FrameSample] = []
        stats: list[FrameStats] = []
        prev_thumb: np.ndarray | None = None
        prev_scene = -1
        t0 = time.perf_counter()
        next_log = 300.0
        frames = iter_frames(
            tools,
            Path(src.path),
            start=0.0,
            duration=src.duration,
            fps=cfg.sample_fps,
            size=dec_size,
        )
        # Mouth activity only matters near speech (the speaker window reaches this far).
        regions = sorted(vad.regions, key=lambda r: r.start)
        margin = SpeakerParams().min_window_samples / cfg.sample_fps
        ri = 0
        for t, frame in prefetch(frames, depth=8):
            scene = max(0, bisect.bisect_right(scene_starts, t) - 1)
            while ri < len(regions) and regions[ri].end + margin < t:
                ri += 1
            near_speech = ri < len(regions) and regions[ri].start - margin <= t
            samples.append(analyzer.process(t, frame, scene, mouth_wanted=near_speech))
            thumb = motion_thumb(frame)
            motion = (
                motion_between(prev_thumb, thumb)
                if prev_thumb is not None and scene == prev_scene
                else None
            )
            stats.append(FrameStats(t=t, screen=screen_score(frame), motion=motion))
            prev_thumb, prev_scene = thumb, scene
            if t >= next_log:
                log.info("visual: %.0f / %.0f s", t, src.duration)
                next_log += 300.0
        elapsed = time.perf_counter() - t0
        if not samples:
            raise StageError(self.name, f"no frames decoded from {src.path}")

        prune_and_renumber(samples, MIN_TRACK_OBS)
        fallbacks = assign_active_speakers(samples, vad.regions)
        tracks = build_tracks(samples)
        shots = summarize_shots(scenes, samples, stats)
        write_model(
            out_dir / VISUAL_FILE,
            VisualAnalysis(
                sample_fps=cfg.sample_fps,
                analysis_width=det_size[0],
                analysis_height=det_size[1],
                detector=detector.name,
                landmarker=mouth is not None,
                samples=samples,
                tracks=tracks,
                shots=shots,
            ),
        )
        timing = analyzer.timings()
        active = sum(1 for s in samples if s.active_track is not None)
        return {
            **timing,
            "elapsed_s": round(elapsed, 2),
            "ms_per_frame": round(1000 * elapsed / len(samples), 2),
            "tracks": len(tracks),
            "active_samples": active,
            "speaker_fallback_samples": fallbacks,
            "landmarker": mouth is not None,
            "shot_types": _count(s.shot_type for s in shots),
        }


def _count(values: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))
