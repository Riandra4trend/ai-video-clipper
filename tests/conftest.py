"""Shared fixtures: FFmpeg discovery, synthetic speech (Windows SAPI), sample media."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from clipper.config import AppConfig, ToolsConfig
from clipper.errors import ToolNotFoundError
from clipper.media.ffmpeg import Tools, find_tools

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_VIDEO = ROOT / "data" / "samples" / "startalk_iss.mp4"
VOICES = {"male": "Microsoft David Desktop", "female": "Microsoft Zira Desktop"}


@pytest.fixture(scope="session")
def tools() -> Tools:
    try:
        return find_tools(ToolsConfig())
    except ToolNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.fixture
def cfg(tmp_path: Path) -> AppConfig:
    """Default config with an isolated workspace (model cache stays shared)."""
    return AppConfig.model_validate({"paths": {"workspace": str(tmp_path / "ws")}})


def synthesize_speech(text: str, out: Path, voice: str = "male", rate: int = 0) -> Path:
    """Render ``text`` to a WAV with Windows SAPI. Skips the test when unavailable."""
    if sys.platform != "win32" or shutil.which("powershell") is None:
        pytest.skip("Windows SAPI text-to-speech unavailable")
    out.parent.mkdir(parents=True, exist_ok=True)
    script = out.with_suffix(".ps1")
    escaped = text.replace('"', "'")
    script.write_text(
        "Add-Type -AssemblyName System.Speech\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        f'$s.SelectVoice("{VOICES.get(voice, voice)}")\n'
        f"$s.Rate = {rate}\n"
        f'$s.SetOutputToWaveFile("{out}")\n'
        f'$s.Speak("{escaped}")\n'
        "$s.Dispose()\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0 or not out.is_file():
        pytest.skip(f"text-to-speech failed: {proc.stderr.strip()[-300:]}")
    return out


def concat_audio(tools: Tools, parts: list[Path], out: Path, gap_s: float = 0.6) -> Path:
    """Concatenate WAV parts with ``gap_s`` of silence between them (16 kHz mono)."""
    inputs: list[str] = []
    filters: list[str] = []
    labels: list[str] = []
    for i, part in enumerate(parts):
        inputs += ["-i", str(part)]
        filters.append(
            f"[{i}:a]aresample=16000,aformat=channel_layouts=mono,apad=pad_dur={gap_s}[a{i}]"
        )
        labels.append(f"[a{i}]")
    graph = ";".join(filters) + f";{''.join(labels)}concat=n={len(parts)}:v=0:a=1[out]"
    subprocess.run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out),
        ],
        check=True,
    )
    return out


def make_video(
    tools: Tools,
    out: Path,
    *,
    audio: Path | None,
    duration: float | None = None,
    size: tuple[int, int] = (640, 360),
    fps: int = 25,
    source: str = "testsrc2",
) -> Path:
    """Synthetic H.264/AAC MP4 from an lavfi video source plus optional audio file."""
    args = [tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error"]
    dur = ["-t", f"{duration}"] if duration else []
    args += ["-f", "lavfi", *dur, "-i", f"{source}=size={size[0]}x{size[1]}:rate={fps}"]
    if audio is not None:
        args += ["-i", str(audio), "-shortest"]
    else:
        args += ["-f", "lavfi", *dur, "-i", "sine=frequency=440:sample_rate=48000"]
        args += ["-shortest"]
    args += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(out),
    ]
    subprocess.run(args, check=True)
    return out


@pytest.fixture(scope="session")
def sample_video() -> Path:
    if not SAMPLE_VIDEO.is_file():
        pytest.skip("data/samples/startalk_iss.mp4 not downloaded")
    return SAMPLE_VIDEO
