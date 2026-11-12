"""Helpers to drive framing + render through the real Pipeline with fixed upstream artifacts."""

from __future__ import annotations

import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from clipper.config import AppConfig
from clipper.media.ingest import IngestStage
from clipper.pipeline.factory import create_job, open_workspace, register_source
from clipper.pipeline.stage import Pipeline, RunContext, Stage, StageOutput
from clipper.render.framing import FramingStage
from clipper.render.stage import RenderStage
from clipper.schemas.edl import EDL, ClipEDL, EvidenceRefs, SubtitleWord
from clipper.schemas.transcript import Transcript, Word
from clipper.schemas.visual import (
    FaceDet,
    FrameSample,
    Scene,
    SceneAnalysis,
    ShotInfo,
    VisualAnalysis,
)
from clipper.storage.io import write_model


class FixedStage(Stage):
    """Writes prebuilt artifacts (stands in for upstream stages in tests)."""

    version = "1"

    def __init__(
        self, name: str, scope: str, files: Mapping[str, BaseModel], deps: tuple[str, ...] = ()
    ) -> None:
        self.name = name  # type: ignore[misc]
        self.scope = scope  # type: ignore[misc]
        self.deps = deps  # type: ignore[misc]
        self.files = dict(files)

    def config_slice(self, ctx: RunContext) -> Any:
        return {k: v.model_dump(mode="json") for k, v in self.files.items()}

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        for name, model in self.files.items():
            write_model(out_dir / name, model)
        return {}


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as fh:
        return fh.getnframes() / fh.getframerate()


def phrase_words(
    phrases: Sequence[tuple[str, float, float]], speaker: str | None = "S0"
) -> list[SubtitleWord]:
    """Spread each phrase's words evenly over its (start, end) span (clip-relative)."""
    out: list[SubtitleWord] = []
    for text, s, e in phrases:
        toks = text.split()
        step = (e - s) / len(toks)
        for k, tok in enumerate(toks):
            out.append(
                SubtitleWord(
                    text=tok,
                    start=round(s + k * step, 3),
                    end=round(s + (k + 0.85) * step, 3),
                    speaker=speaker,
                    source_word=len(out),
                )
            )
    return out


def make_clip(
    clip_id: str,
    source_sha: str,
    source_path: str,
    start: float,
    end: float,
    words: list[SubtitleWord],
    title: str = "Test clip",
) -> ClipEDL:
    return ClipEDL(
        clip_id=clip_id,
        rank=1,
        status="approved",
        decision_source="human",
        source_sha256=source_sha,
        source_path=source_path,
        start=start,
        end=end,
        content_start=start + words[0].start,
        content_end=start + words[-1].end,
        sentence_start=0,
        sentence_end=1,
        transcript=" ".join(w.text for w in words),
        words=words,
        speakers=[],
        title=title,
        evidence=EvidenceRefs(sentence_ids=(0, 1)),
    )


def moving_face_visual(duration: float, fps: float = 2.0) -> VisualAnalysis:
    """One face drifting left -> right (forces a tracked crop for portrait targets)."""
    samples = []
    n = int(duration * fps) + 1
    for i in range(n):
        t = i / fps
        x = 0.25 + 0.4 * (t / max(duration, 1e-6))
        samples.append(
            FrameSample(
                t=t, faces=[FaceDet(track=0, x=x, y=0.3, w=0.1, h=0.18, score=0.9)], active_track=0
            )
        )
    return VisualAnalysis(
        sample_fps=fps,
        analysis_width=640,
        analysis_height=360,
        detector="synthetic",
        landmarker=False,
        samples=samples,
        tracks=[],
        shots=[
            ShotInfo(
                scene=0,
                shot_type="closeup",
                face_count=1,
                max_face_h=0.18,
                screen_score=0.0,
                motion=0.1,
            )
        ],
    )


def transcript_from_clips(clips: Sequence[ClipEDL], duration: float) -> Transcript:
    """Source transcript containing exactly the clips' words (source time, global indices)."""
    words = sorted(
        (
            Word(
                i=0,
                text=w.text,
                start=round(c.start + w.start, 3),
                end=round(c.start + w.end, 3),
                prob=0.99,
            )
            for c in clips
            for w in c.words
        ),
        key=lambda w: w.start,
    )
    words = [w.model_copy(update={"i": i}) for i, w in enumerate(words)]
    return Transcript(
        backend="test",
        model="test",
        device="cpu",
        compute_type="int8",
        language="en",
        language_probability=1.0,
        duration=duration,
        alignment="whisper-dtw",
        segments=[],
        words=words,
    )


def build_pipeline(
    cfg: AppConfig,
    video: Path,
    clips: list[ClipEDL] | None,
    visual: VisualAnalysis,
    duration: float,
) -> tuple[Pipeline, Path]:
    ws = open_workspace(cfg)
    src = register_source(ws, cfg, video)
    job = create_job(ws, src, cfg, job_id="testjob")
    clips = [
        c.model_copy(update={"source_sha256": src.sha256, "source_path": src.path})
        for c in clips or []
    ]
    edl = EDL(job_id=job.job_id, source_id=src.source_id, profile="test", clips=clips)
    scenes = SceneAnalysis(
        detector="synthetic",
        threshold=0.0,
        scenes=[Scene(i=0, start=0.0, end=duration)],
        keyframes=[],
    )
    stages: dict[str, Stage] = {
        "ingest": IngestStage(),
        "transcribe": FixedStage(
            "transcribe", "source", {"transcript.json": transcript_from_clips(clips, duration)}
        ),
        "edl": FixedStage("edl", "job", {"edl.json": edl}),
        "visual": FixedStage("visual", "source", {"visual.json": visual}),
        "scenes": FixedStage("scenes", "source", {"scenes.json": scenes}),
        "framing": FramingStage(),
        "render": RenderStage(),
    }
    ctx = RunContext(cfg=cfg, ws=ws, source=src, job=job)
    return Pipeline(ctx, stages), ws.job_dir(job.job_id)
