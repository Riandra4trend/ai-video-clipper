from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest
import soundfile as sf

from clipper.asr.transcribe import quick_transcribe, transcribe_wav
from clipper.config import AppConfig, AsrConfig
from clipper.media.ffmpeg import Tools
from conftest import concat_audio, synthesize_speech

TEXT = [
    "Good morning and welcome aboard the International Space Station.",
    "Today we will talk about how plants grow without gravity.",
]


def norm_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def wer(ref: list[str], hyp: list[str]) -> float:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / max(1, len(ref))


@pytest.mark.media
@pytest.mark.models
def test_tts_sentence_pair_is_transcribed_with_sane_word_timing(
    tools: Tools, cfg: AppConfig, tmp_path: Path
) -> None:
    parts = [
        synthesize_speech(TEXT[0], tmp_path / "a.wav", voice="male"),
        synthesize_speech(TEXT[1], tmp_path / "b.wav", voice="female"),
    ]
    wav = concat_audio(tools, parts, tmp_path / "pair.wav", gap_s=1.0)
    duration = sf.info(str(wav)).duration

    asr = AsrConfig(model="base", device="cpu")
    transcript, metrics = transcribe_wav(wav, asr, cfg.vad, cfg.models_dir)

    words = transcript.words
    assert words, "no words recognised"
    assert [w.i for w in words] == list(range(len(words)))
    for prev, cur in itertools.pairwise(words):
        assert cur.start >= prev.end
    assert all(0.0 <= w.start <= w.end <= duration for w in words)
    assert transcript.language == "en"
    assert metrics["dropped_words"] == 0

    error = wer(norm_words(" ".join(TEXT)), norm_words(transcript.text))
    assert error <= 0.25, transcript.text

    # Words of the second sentence must start after the first sentence's audio ended.
    first_len = sf.info(str(parts[0])).duration
    plants = next(w for w in words if norm_words(w.text) == ["plants"])
    assert plants.start > first_len

    quick = quick_transcribe(
        wav, model="base", models_dir=cfg.models_dir, language="en", device="cpu"
    )
    assert wer(norm_words(" ".join(TEXT)), norm_words(quick)) <= 0.25
