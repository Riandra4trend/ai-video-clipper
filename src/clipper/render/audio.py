"""Audio for renders: two-pass EBU R128 loudness normalization and music beds with ducking."""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clipper.errors import MediaError
from clipper.media.ffmpeg import Tools, run
from clipper.schemas.edl import ExportSettings, MusicSpec

_LOUDNORM_JSON = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.S)


@dataclass(frozen=True)
class Loudness:
    integrated: float
    true_peak: float
    lra: float
    threshold: float
    offset: float

    @property
    def silent(self) -> bool:
        return not math.isfinite(self.integrated) or self.integrated < -69.0


def _parse_loudnorm(stderr: str, what: str) -> Loudness:
    match = _LOUDNORM_JSON.search(stderr)
    if not match:
        raise MediaError(f"could not parse loudness measurement for {what}")
    data = json.loads(match.group(0))

    def num(key: str) -> float:
        try:
            return float(data[key])
        except (KeyError, TypeError, ValueError):
            return -math.inf

    return Loudness(
        integrated=num("input_i"),
        true_peak=num("input_tp"),
        lra=max(0.0, num("input_lra")),
        threshold=num("input_thresh"),
        offset=num("target_offset") if math.isfinite(num("target_offset")) else 0.0,
    )


def measure_segment(
    tools: Tools, src: Path, start: float | None = None, duration: float | None = None
) -> Loudness:
    """First loudnorm pass over the first audio stream of ``src`` (optionally a segment)."""
    seek = ["-ss", f"{start:.6f}", "-t", f"{duration:.6f}"] if start is not None else []
    proc = run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            *seek,
            "-i",
            str(src),
            "-map",
            "0:a:0",
            "-af",
            "loudnorm=print_format=json",
            "-vn",
            "-f",
            "null",
            "-",
        ]
    )
    return _parse_loudnorm(proc.stderr, str(src))


def loudnorm_filter(measured: Loudness, export: ExportSettings) -> str | None:
    """Second-pass loudnorm with measured values (linear when possible); None for silence."""
    if measured.silent or not export.normalize_audio:
        return None
    tp = measured.true_peak if math.isfinite(measured.true_peak) else -99.0
    thresh = measured.threshold if math.isfinite(measured.threshold) else -70.0
    return (
        f"loudnorm=I={export.loudness_lufs}:TP={export.true_peak_db}:LRA={export.loudness_range}"
        f":measured_I={measured.integrated:.2f}:measured_TP={tp:.2f}"
        f":measured_LRA={measured.lra:.2f}:measured_thresh={thresh:.2f}"
        f":offset={measured.offset:.2f}:linear=true:print_format=summary"
    )


def limiter(export: ExportSettings) -> str:
    """Peak limiter at the true-peak target (sample-peak limiter, 4x oversampling margin)."""
    lin = 10 ** ((export.true_peak_db - 0.3) / 20)
    return f"alimiter=limit={max(0.0625, min(1.0, lin)):.4f}:level=0:attack=5:release=50"


def audio_graph(
    *,
    speech_in: str,
    music_in: str | None,
    duration: float,
    norm: str | None,
    music: MusicSpec | None,
    export: ExportSettings,
    out_label: str = "aout",
) -> str:
    """filter_complex chain: speech normalization, optional ducked music bed, exact length."""
    rate = export.audio_sample_rate
    fmt = f"aresample={rate},aformat=sample_fmts=fltp:channel_layouts=stereo"
    trim = f"apad=whole_dur={duration:.6f},atrim=end={duration:.6f},asetpts=PTS-STARTPTS"
    speech = f"[{speech_in}]{fmt}"
    if norm:
        speech += f",{norm},{fmt}"
    if music is None or music_in is None:
        tail = f",{limiter(export)}" if norm else ""
        return f"{speech},{trim}{tail}[{out_label}]"
    fade = max(0.0, min(music.fade_s, duration / 2))
    bed = (
        f"[{music_in}]{fmt},volume={music.volume_db}dB,atrim=end={duration:.6f},"
        f"asetpts=PTS-STARTPTS"
    )
    if fade > 0:
        bed += f",afade=t=in:d={fade:.3f},afade=t=out:st={duration - fade:.6f}:d={fade:.3f}"
    if music.duck:
        return (
            f"{speech},{trim},asplit=2[sp][sc];{bed}[bed];"
            "[bed][sc]sidechaincompress=threshold=0.02:ratio=8:attack=40:release=500[duck];"
            f"[sp][duck]amix=inputs=2:duration=first:normalize=0,{limiter(export)}[{out_label}]"
        )
    return (
        f"{speech},{trim}[sp];{bed}[bed];"
        f"[sp][bed]amix=inputs=2:duration=first:normalize=0,{limiter(export)}[{out_label}]"
    )


def remux_audio(tools: Tools, src_mp4: Path, dst_mp4: Path, export: ExportSettings) -> Loudness:
    """Re-normalize the audio of a rendered MP4 (video stream copied). Returns pass-1 values."""
    measured = measure_segment(tools, src_mp4)
    norm = loudnorm_filter(measured, export) or "anull"
    fmt = f"aresample={export.audio_sample_rate},aformat=sample_fmts=fltp:channel_layouts=stereo"
    run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src_mp4),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-c:v",
            "copy",
            "-af",
            f"{fmt},{norm},{fmt},{limiter(export)}",
            "-c:a",
            export.audio_codec,
            "-b:a",
            export.audio_bitrate,
            "-ar",
            str(export.audio_sample_rate),
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
    )
    return measured


def decode_mono(tools: Tools, path: Path, rate: int = 16000) -> np.ndarray:
    """Whole audio track of a (short) rendered clip as float32 mono samples."""
    proc = subprocess.run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip()[-600:]
        raise MediaError(f"cannot decode audio of {path}: {tail}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
