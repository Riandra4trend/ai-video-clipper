"""Streaming access to the analysis WAV (mono float32 in [-1, 1]) without loading it whole."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from clipper.errors import ConfigError, MediaError


@dataclass(frozen=True)
class WavInfo:
    sample_rate: int
    frames: int

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate if self.sample_rate else 0.0


def wav_info(path: Path) -> WavInfo:
    try:
        info = sf.info(str(path))
    except RuntimeError as exc:
        raise MediaError(f"cannot read audio {path}: {exc}") from exc
    return WavInfo(sample_rate=int(info.samplerate), frames=int(info.frames))


def require_rate(info: WavInfo, rate: int, what: str) -> None:
    if info.sample_rate != rate:
        raise ConfigError(
            f"{what} needs {rate} Hz analysis audio but ingest produced {info.sample_rate} Hz; "
            f"set ingest.audio_sample_rate: {rate}"
        )


def _mono(data: np.ndarray) -> np.ndarray:
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32)


def iter_blocks(path: Path, block_samples: int) -> Iterator[np.ndarray]:
    """Yield consecutive mono float32 blocks of ``block_samples`` (the last may be shorter)."""
    with sf.SoundFile(str(path)) as fh:
        while True:
            data = fh.read(block_samples, dtype="float32", always_2d=False)
            if len(data) == 0:
                return
            yield _mono(data)


def read_span(path: Path, start: int, count: int) -> np.ndarray:
    """Mono float32 samples ``[start, start + count)``; out-of-range parts are zero-filled."""
    out = np.zeros(max(0, count), dtype=np.float32)
    if count <= 0:
        return out
    with sf.SoundFile(str(path)) as fh:
        lo = max(0, start)
        hi = min(fh.frames, start + count)
        if hi > lo:
            fh.seek(lo)
            data = _mono(fh.read(hi - lo, dtype="float32", always_2d=False))
            out[lo - start : lo - start + len(data)] = data
    return out
