"""Phase 1: ingestion. Source hashing/probing happens when the source is registered
(``pipeline.factory.register_source``); this stage extracts the analysis audio track."""

from __future__ import annotations

import wave
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from clipper.media.ffmpeg import extract_audio, find_tools
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.media import ExtractedAudio
from clipper.storage.io import sha256_file, write_model

AUDIO_FILE = "audio.wav"
AUDIO_META = "audio.json"


class IngestStage(Stage):
    name = "ingest"
    version = "1"
    scope = "source"
    description = "extract mono analysis audio"

    def config_slice(self, ctx: RunContext) -> Any:
        return {"sample_rate": ctx.cfg.ingest.audio_sample_rate}

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        tools = find_tools(ctx.cfg.tools)
        wav = out_dir / AUDIO_FILE
        extract_audio(tools, Path(ctx.source.path), wav, ctx.cfg.ingest.audio_sample_rate)
        with wave.open(str(wav), "rb") as fh:
            frames = fh.getnframes()
            rate = fh.getframerate()
            channels = fh.getnchannels()
        meta = ExtractedAudio(
            path=AUDIO_FILE,
            sample_rate=rate,
            channels=channels,
            duration=frames / rate if rate else 0.0,
            sha256=sha256_file(wav),
        )
        write_model(out_dir / AUDIO_META, meta)
        return {"audio_duration": round(meta.duration, 3), "sample_rate": rate}


def audio_path(ingest: StageOutput) -> Path:
    """Absolute path of the extracted analysis WAV."""
    return ingest.path(AUDIO_FILE)
