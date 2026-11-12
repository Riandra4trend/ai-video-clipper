from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from clipper.asr.diarize import annotation_turns, diarize, overlap_ratio, postprocess
from clipper.asr.vad import detect_speech
from clipper.config import AppConfig, DiarizationConfig
from clipper.errors import ConfigError
from clipper.media.ffmpeg import Tools
from clipper.schemas.transcript import SpeakerTurn, SpeechRegion, VadResult
from conftest import concat_audio, synthesize_speech


def test_turns_are_clipped_to_speech_merged_and_labelled_by_first_appearance() -> None:
    speech = [SpeechRegion(start=1.0, end=4.0), SpeechRegion(start=5.0, end=9.0)]
    raw = [
        (5.5, 7.0, "3"),  # out of order on purpose
        (0.0, 2.0, "7"),  # starts before speech -> clipped to 1.0
        (2.1, 3.0, "7"),  # gap 0.1 s to the previous "7" turn -> merged
        (3.0, 4.6, "3"),  # tail in non-speech -> clipped to 4.0
        (7.2, 9.5, "3"),  # gap 0.2 s -> merged with 5.5-7.0
        (9.6, 12.0, "7"),  # entirely outside speech -> removed
    ]
    turns = postprocess(raw, speech)
    assert [(t.start, t.end, t.speaker) for t in turns] == [
        (1.0, 3.0, "SPEAKER_00"),
        (3.0, 4.0, "SPEAKER_01"),
        (5.5, 9.0, "SPEAKER_01"),  # clipping never extends a turn into speech it did not cover
    ]
    assert all(t.confidence is None for t in turns)


def test_same_speaker_turns_are_not_merged_across_another_speaker() -> None:
    raw = [(0.0, 1.0, "a"), (1.05, 1.25, "b"), (1.3, 2.0, "a")]
    turns = postprocess(raw, None)
    assert [t.speaker for t in turns] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]


def test_overlap_ratio_counts_time_with_two_or_more_speakers() -> None:
    turns = [
        SpeakerTurn(start=0.0, end=4.0, speaker="SPEAKER_00"),
        SpeakerTurn(start=3.0, end=6.0, speaker="SPEAKER_01"),
        SpeakerTurn(start=8.0, end=10.0, speaker="SPEAKER_00"),
    ]
    assert overlap_ratio(turns) == pytest.approx(1.0 / 8.0)
    assert overlap_ratio([]) == 0.0


@dataclass
class FakeSegment:
    start: float
    end: float


class FakeAnnotation:
    def __init__(self, tracks: list[tuple[float, float, str]]) -> None:
        self.tracks = tracks

    def itertracks(self, yield_label: bool = False):  # type: ignore[no-untyped-def]
        for i, (s, e, label) in enumerate(self.tracks):
            yield FakeSegment(s, e), f"t{i}", label


@dataclass
class FakeDiarizeOutput:
    speaker_diarization: FakeAnnotation
    exclusive_speaker_diarization: FakeAnnotation


def test_pyannote_output_prefers_exclusive_diarization() -> None:
    regular = FakeAnnotation([(0.0, 2.0, "A"), (1.5, 3.0, "B")])
    exclusive = FakeAnnotation([(0.0, 1.5, "A"), (1.5, 3.0, "B")])
    assert annotation_turns(FakeDiarizeOutput(regular, exclusive)) == [
        (0.0, 1.5, "A"),
        (1.5, 3.0, "B"),
    ]
    # pyannote.audio 3.x returns the Annotation directly
    assert annotation_turns(regular) == [(0.0, 2.0, "A"), (1.5, 3.0, "B")]
    with pytest.raises(TypeError):
        annotation_turns(object())


def test_pyannote_backend_without_package_or_token_is_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLIPPER_TEST_NO_TOKEN", raising=False)
    cfg = DiarizationConfig(backend="pyannote", hf_token_env="CLIPPER_TEST_NO_TOKEN")
    vad = VadResult(threshold=0.5, regions=[SpeechRegion(start=0, end=1)], speech_ratio=1.0)
    with pytest.raises(ConfigError, match=r"pyannote|CLIPPER_TEST_NO_TOKEN"):
        diarize(tmp_path / "missing.wav", cfg, vad, tmp_path)


def test_disabled_diarization_reports_no_speakers(tmp_path: Path) -> None:
    vad = VadResult(threshold=0.5, regions=[SpeechRegion(start=0, end=1)], speech_ratio=1.0)
    result = diarize(tmp_path / "x.wav", DiarizationConfig(enabled=False), vad, tmp_path)
    assert (result.enabled, result.backend, result.num_speakers, result.turns) == (
        False,
        "none",
        0,
        [],
    )
    assert result.notes


CONVERSATION = [
    ("male", "So tell me, what does a normal morning look like up there on the station?"),
    ("female", "We wake up around six, check the schedule, and then eat a quick breakfast."),
    ("male", "And do you ever get used to floating while you try to brush your teeth?"),
    ("female", "Honestly it takes about a week, after that it feels completely natural."),
    ("male", "That is amazing. What do you miss the most from home?"),
    ("female", "Fresh food, rain, and the sound of the wind in the trees."),
]


def _extent(path: Path) -> tuple[float, float, float]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    loud = np.flatnonzero(np.abs(data) > 0.02 * np.abs(data).max())
    return loud[0] / sr, loud[-1] / sr, len(data) / sr


@pytest.mark.media
@pytest.mark.models
def test_two_voice_conversation_yields_two_alternating_speakers(
    tools: Tools, cfg: AppConfig, tmp_path: Path
) -> None:
    gap = 0.7
    parts = [
        synthesize_speech(text, tmp_path / f"t{i}.wav", voice=voice)
        for i, (voice, text) in enumerate(CONVERSATION)
    ]
    wav = concat_audio(tools, parts, tmp_path / "dialog.wav", gap_s=gap)
    truth: list[tuple[float, float]] = []
    offset = 0.0
    for p in parts:
        first, last, length = _extent(p)
        truth.append((offset + first, offset + last))
        offset += length + gap

    vad = detect_speech(wav, cfg.vad)
    result = diarize(wav, cfg.diarization, vad, cfg.models_dir)

    assert result.num_speakers == 2
    # A speaker may pause mid-turn (sentence break > merge gap), so compare speaker runs:
    # consecutive turns with the same label form one conversational turn.
    runs: list[list[float | str]] = []
    for t in result.turns:
        if runs and runs[-1][2] == t.speaker:
            runs[-1][1] = t.end
        else:
            runs.append([t.start, t.end, t.speaker])
    expected_labels = ["SPEAKER_00", "SPEAKER_01"] * (len(CONVERSATION) // 2)
    assert [r[2] for r in runs] == expected_labels
    for (run_start, run_end, _), (start, end) in zip(runs, truth, strict=True):
        assert abs(float(run_start) - start) <= 0.5
        assert abs(float(run_end) - end) <= 0.5
