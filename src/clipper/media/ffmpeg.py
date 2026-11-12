"""FFmpeg / FFprobe helpers: discovery, probing, audio extraction, frame pipes, analysis filters."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from clipper.config import ToolsConfig
from clipper.errors import MediaError, ToolNotFoundError
from clipper.schemas.media import AudioStreamInfo, SourceVideo, VideoStreamInfo

log = logging.getLogger(__name__)

INSTALL_HINT = (
    "Install FFmpeg (Windows: `winget install Gyan.FFmpeg.Essentials`, then open a new shell) "
    "or set tools.ffmpeg / tools.ffprobe in clipper.yaml."
)


@dataclass(frozen=True)
class Tools:
    ffmpeg: str
    ffprobe: str


def _winget_candidates(name: str) -> list[Path]:
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return []
    base = Path(local) / "Microsoft" / "WinGet"
    found = [base / "Links" / f"{name}.exe"]
    packages = base / "Packages"
    if packages.is_dir():
        found.extend(sorted(packages.glob(f"*FFmpeg*/*/bin/{name}.exe"), reverse=True))
    return found


def _resolve(configured: str, name: str) -> str:
    if Path(configured).is_file():
        return str(Path(configured).resolve())
    which = shutil.which(configured)
    if which:
        return which
    for candidate in _winget_candidates(name):
        if candidate.is_file():
            return str(candidate)
    raise ToolNotFoundError(f"{name} not found ({configured!r}). {INSTALL_HINT}")


@cache
def _find_tools_cached(ffmpeg: str, ffprobe: str) -> Tools:
    return Tools(ffmpeg=_resolve(ffmpeg, "ffmpeg"), ffprobe=_resolve(ffprobe, "ffprobe"))


def find_tools(cfg: ToolsConfig) -> Tools:
    return _find_tools_cached(cfg.ffmpeg, cfg.ffprobe)


def run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a command capturing text output; raise MediaError with the stderr tail on failure."""
    log.debug("exec: %s", subprocess.list2cmdline(cmd))
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ToolNotFoundError(f"cannot execute {cmd[0]}: {exc}. {INSTALL_HINT}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"{Path(cmd[0]).name} timed out after {timeout}s") from exc
    if check and proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-25:])
        raise MediaError(f"{Path(cmd[0]).name} failed (exit {proc.returncode}):\n{tail}")
    return proc


# ---------------------------------------------------------------- probing


def probe(tools: Tools, path: Path) -> dict[str, Any]:
    proc = run(
        [
            tools.ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    data: dict[str, Any] = json.loads(proc.stdout or "{}")
    return data


def _rate(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rotation(stream: dict[str, Any]) -> int:
    for side in stream.get("side_data_list", []) or []:
        if "rotation" in side:
            return round(float(side["rotation"])) % 360
    tag = (stream.get("tags") or {}).get("rotate")
    return int(tag) % 360 if tag is not None else 0


def parse_video_stream(stream: dict[str, Any]) -> VideoStreamInfo:
    avg = stream.get("avg_frame_rate") or "0/0"
    raw = stream.get("r_frame_rate") or "0/0"
    fps = _rate(avg) or _rate(raw)
    return VideoStreamInfo(
        index=int(stream["index"]),
        codec=str(stream.get("codec_name", "unknown")),
        width=int(stream.get("width") or 0),
        height=int(stream.get("height") or 0),
        fps=round(fps, 4),
        avg_frame_rate=avg,
        r_frame_rate=raw,
        pix_fmt=stream.get("pix_fmt"),
        rotation=_rotation(stream),
        sample_aspect_ratio=stream.get("sample_aspect_ratio"),
        bit_rate=_int(stream.get("bit_rate")),
        nb_frames=_int(stream.get("nb_frames")),
        duration=_float(stream.get("duration")),
    )


def parse_audio_stream(stream: dict[str, Any]) -> AudioStreamInfo:
    return AudioStreamInfo(
        index=int(stream["index"]),
        codec=str(stream.get("codec_name", "unknown")),
        sample_rate=int(stream.get("sample_rate") or 0),
        channels=int(stream.get("channels") or 0),
        channel_layout=stream.get("channel_layout"),
        bit_rate=_int(stream.get("bit_rate")),
        duration=_float(stream.get("duration")),
    )


def build_source(
    tools: Tools, path: Path, sha256: str, user_metadata: dict[str, Any] | None = None
) -> SourceVideo:
    data = probe(tools, path)
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    video = next(
        (
            parse_video_stream(s)
            for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    audio = next((parse_audio_stream(s) for s in streams if s.get("codec_type") == "audio"), None)
    duration = _float(fmt.get("duration")) or (video.duration if video else None) or 0.0
    if duration <= 0:
        raise MediaError(f"{path} has no measurable duration")
    if audio is None:
        raise MediaError(f"{path} has no audio stream; speech-driven clipping needs audio")
    tags = {str(k): str(v) for k, v in (fmt.get("tags") or {}).items()}
    return SourceVideo(
        source_id=sha256[:16],
        sha256=sha256,
        path=str(path.resolve()),
        file_size=path.stat().st_size,
        duration=duration,
        container=str(fmt.get("format_name", "unknown")),
        video=video,
        audio=audio,
        tags=tags,
        user_metadata=user_metadata or {},
        ingested_at=datetime.now(UTC),
    )


# ---------------------------------------------------------------- extraction


def extract_audio(tools: Tools, src: Path, dst: Path, sample_rate: int = 16000) -> None:
    """Decode the first audio stream to mono 16-bit PCM WAV."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )


def even(value: float) -> int:
    return max(2, round(value / 2.0) * 2)


def scaled_size(src_w: int, src_h: int, width: int) -> tuple[int, int]:
    """Even (w, h) with the given width preserving the display aspect ratio."""
    width = even(width)
    return width, even(width * src_h / max(1, src_w))


def iter_frames(
    tools: Tools,
    src: Path,
    *,
    start: float,
    duration: float,
    fps: float,
    size: tuple[int, int],
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(source_time, BGR uint8 frame)`` sampled at ``fps`` over [start, start+duration)."""
    w, h = size
    cmd = [
        tools.ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{max(0.0, duration):.3f}",
        "-i",
        str(src),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"fps={fps},scale={w}:{h}:flags=bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    frame_bytes = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    index = 0
    completed = False
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            index += 1
            yield start + (index - 1) / fps, frame
        completed = True
    finally:
        if not completed:
            # Consumer stopped early (or failed): ffmpeg would only hit a broken pipe.
            proc.kill()
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        code = proc.wait()
    if code != 0 and index == 0:
        raise MediaError(f"ffmpeg frame pipe failed (exit {code}): {stderr.strip()[-800:]}")


def frame_at(tools: Tools, src: Path, t: float, size: tuple[int, int]) -> np.ndarray:
    """Single decoded frame at time ``t`` (BGR)."""
    for _, frame in iter_frames(tools, src, start=t, duration=0.5, fps=25, size=size):
        return frame
    raise MediaError(f"no frame decoded at t={t:.2f}s from {src}")


# ---------------------------------------------------------------- analysis filters

_BLACK_RE = re.compile(r"black_start:(?P<s>[\d.]+)\s+black_end:(?P<e>[\d.]+)")
_SIL_START_RE = re.compile(r"silence_start:\s*(?P<s>-?[\d.]+)")
_SIL_END_RE = re.compile(r"silence_end:\s*(?P<e>-?[\d.]+)")


def detect_black(
    tools: Tools, path: Path, min_duration: float = 0.1, pix_threshold: float = 0.10
) -> list[tuple[float, float]]:
    proc = run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-i",
            str(path),
            "-vf",
            f"blackdetect=d={min_duration}:pix_th={pix_threshold}",
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    return [(float(m["s"]), float(m["e"])) for m in _BLACK_RE.finditer(proc.stderr)]


def detect_silence(
    tools: Tools, path: Path, noise_db: float = -45.0, min_duration: float = 1.0
) -> list[tuple[float, float]]:
    proc = run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-i",
            str(path),
            "-af",
            f"silencedetect=n={noise_db}dB:d={min_duration}",
            "-vn",
            "-f",
            "null",
            "-",
        ]
    )
    starts = [float(m["s"]) for m in _SIL_START_RE.finditer(proc.stderr)]
    ends = [float(m["e"]) for m in _SIL_END_RE.finditer(proc.stderr)]
    out: list[tuple[float, float]] = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else float("inf")
        out.append((max(0.0, s), e))
    return out


def measure_loudness(tools: Tools, path: Path) -> dict[str, float]:
    """EBU R128 integrated loudness (LUFS), loudness range (LU) and true peak (dBTP)."""
    proc = run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-i",
            str(path),
            "-af",
            "loudnorm=print_format=json",
            "-vn",
            "-f",
            "null",
            "-",
        ]
    )
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.S)
    if not match:
        raise MediaError(f"could not parse loudness measurement for {path}")
    data = json.loads(match.group(0))
    return {
        "integrated_lufs": float(data["input_i"]),
        "loudness_range": float(data["input_lra"]),
        "true_peak_db": float(data["input_tp"]),
        "threshold": float(data["input_thresh"]),
        "target_offset": float(data.get("target_offset", 0.0)),
    }


def decode_errors(tools: Tools, path: Path) -> list[str]:
    """Fully decode the file and return any decoder error lines (empty = clean)."""
    proc = run(
        [tools.ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-"],
        check=False,
    )
    lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    if proc.returncode != 0 and not lines:
        lines.append(f"ffmpeg exited with {proc.returncode}")
    return lines
