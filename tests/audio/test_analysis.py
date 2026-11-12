from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from clipper.audio.analysis import analyze_curves, speech_rate
from clipper.schemas.transcript import SpeechRegion, Word

SR = 16000


def harmonic_tone(f0: float, seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    wave = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
    return (amp * wave / np.max(np.abs(wave))).astype(np.float32)


def test_curves_track_level_and_pitch_only_inside_speech(tmp_path: Path) -> None:
    # 2 s silence, 3 s of a 150 Hz voiced tone, 2 s silence, 3 s of a 220 Hz tone (not speech)
    audio = np.concatenate(
        [
            np.zeros(2 * SR, np.float32),
            harmonic_tone(150.0, 3.0),
            np.zeros(2 * SR, np.float32),
            harmonic_tone(220.0, 3.0),
        ]
    )
    wav = tmp_path / "tone.wav"
    sf.write(str(wav), audio, SR, subtype="PCM_16")
    regions = [SpeechRegion(start=2.0, end=5.0)]

    rms_db, onset, f0 = analyze_curves(wav, regions, 0.1, pitch=True)

    assert len(rms_db) == len(onset) == len(f0) == 100
    assert np.all(rms_db[:19] <= -90)  # digital silence sits at the floor
    assert np.all((rms_db[22:48] > -20) & (rms_db[22:48] < 0))
    voiced = f0[22:48]
    assert np.all(np.abs(voiced - 150.0) < 150.0 * 0.03)
    assert np.all(f0[:20] == 0) and np.all(f0[50:] == 0)  # silence and non-speech tone
    assert onset[20:22].max() > np.median(onset)  # tone onset stands out


def test_speech_rate_counts_words_in_a_centered_three_second_window() -> None:
    # two words per second between 10 s and 20 s
    words = [
        Word(i=i, text="w", start=10.0 + i * 0.5, end=10.0 + i * 0.5 + 0.3, prob=1.0)
        for i in range(20)
    ]
    rate = speech_rate(words, 300, 0.1)
    assert rate[150] == pytest.approx(2.0, abs=0.1)
    assert rate[50] == 0.0
    assert rate[250] == 0.0
    assert np.all(rate >= 0)
