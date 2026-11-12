from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from clipper.asr.vad import detect_speech, regions_from_probs
from clipper.config import VadConfig
from clipper.media.ffmpeg import Tools
from conftest import concat_audio, synthesize_speech

SENTENCES = [
    "The station orbits the Earth every ninety minutes.",
    "Astronauts exercise two hours a day to stay healthy.",
    "Water is recycled from humidity and from urine.",
]
GAP_S = 1.5


def speech_extent(path: Path, rel_threshold: float = 0.02) -> tuple[float, float, float]:
    """(first, last) audible sample time and total length of a TTS part, in seconds."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    loud = np.flatnonzero(np.abs(data) > rel_threshold * np.abs(data).max())
    return loud[0] / sr, loud[-1] / sr, len(data) / sr


@pytest.mark.media
def test_vad_finds_each_utterance_with_tight_boundaries(tools: Tools, tmp_path: Path) -> None:
    parts = [
        synthesize_speech(text, tmp_path / f"part{i}.wav", voice="male" if i % 2 else "female")
        for i, text in enumerate(SENTENCES)
    ]
    wav = concat_audio(tools, parts, tmp_path / "speech.wav", gap_s=GAP_S)

    expected: list[tuple[float, float]] = []
    offset = 0.0
    for part in parts:
        first, last, length = speech_extent(part)
        expected.append((offset + first, offset + last))
        offset += length + GAP_S

    result = detect_speech(wav, VadConfig())
    assert len(result.regions) == len(SENTENCES)
    for region, (start, end) in zip(result.regions, expected, strict=True):
        assert abs(region.start - start) <= 0.3
        assert abs(region.end - end) <= 0.3
    total = sf.info(str(wav)).duration
    speech = sum(r.end - r.start for r in result.regions)
    assert result.speech_ratio == pytest.approx(speech / total, abs=0.01)


def test_short_dips_do_not_split_speech_but_long_silences_do() -> None:
    cfg = VadConfig(threshold=0.5, min_speech_ms=250, min_silence_ms=300, speech_pad_ms=0)
    win_s = 512 / 16000
    probs = np.concatenate(
        [
            np.full(40, 0.9),  # 1.28 s speech
            np.full(5, 0.1),  # 0.16 s dip -> bridged
            np.full(40, 0.9),
            np.full(40, 0.05),  # 1.28 s silence -> split
            np.full(4, 0.9),  # 0.128 s blip -> shorter than min_speech, discarded
            np.full(40, 0.05),
        ]
    )
    n_samples = len(probs) * 512
    regions = regions_from_probs(probs, cfg, n_samples)
    assert len(regions) == 1
    start, end = (s * win_s / 512 for s in regions[0])
    assert start == pytest.approx(0.0)
    assert end == pytest.approx(85 * win_s)
