from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from clipper.asr.vad import detect_speech
from clipper.audio.analysis import analyze_curves, speech_mask
from clipper.audio.events import (
    YAMNET_WINDOW_S,
    Category,
    EventRule,
    emphasis_events,
    merge_windows,
    silence_events,
    window_label_scores,
)
from clipper.config import VadConfig
from clipper.media.ffmpeg import Tools
from clipper.schemas.transcript import SpeechRegion
from conftest import concat_audio, synthesize_speech


def test_windows_above_threshold_merge_and_short_events_are_discarded() -> None:
    w = YAMNET_WINDOW_S
    scores = [0.1, 0.5, 0.6, 0.1, 0.7, 0.1, 0.1, 0.4, 0.1, 0.1, 0.8, 0.9, 0.95]
    starts = [i * w for i in range(len(scores))]
    rule = EventRule(threshold=0.3, min_duration=1.5, max_gap=w)
    events = merge_windows(starts, scores, w, rule)
    # windows 1-2 and 4 bridge a one-window dip; window 7 is isolated and too short
    assert events == [
        pytest.approx((1 * w, 5 * w, 0.7)),
        pytest.approx((10 * w, 13 * w, 0.95)),
    ]


def test_merge_respects_window_gaps_larger_than_allowed() -> None:
    w = YAMNET_WINDOW_S
    scores = [0.9, 0.1, 0.1, 0.9]
    starts = [i * w for i in range(len(scores))]
    events = merge_windows(starts, scores, w, EventRule(threshold=0.5, min_duration=0.5, max_gap=w))
    assert [(round(s / w), round(e / w)) for s, e, _ in events] == [(0, 1), (3, 4)]


def test_yamnet_classes_map_to_event_labels() -> None:
    scores = window_label_scores(
        [
            Category(16, "Laughter", 0.2),
            Category(19, "Chuckle, chortle", 0.6),
            Category(62, "Applause", 0.4),
            Category(66, "Cheering", 0.3),
            Category(132, "Music", 0.2),
            Category(137, "Guitar", 0.45),  # instrument below the confident level: ignored
            Category(0, "Speech", 0.99),
        ]
    )
    assert scores == {"laughter": 0.6, "applause": 0.4, "cheering": 0.3, "music": 0.2}
    assert window_label_scores([Category(137, "Guitar", 0.8)]) == {"music": 0.8}


def test_silence_events_cover_vad_gaps_of_at_least_one_second() -> None:
    regions = [SpeechRegion(start=2.0, end=5.0), SpeechRegion(start=5.5, end=8.0)]
    events = silence_events(regions, duration=12.0)
    assert [(e.start, e.end) for e in events] == [(0.0, 2.0), (8.0, 12.0)]
    assert all(e.label == "silence" and 0.0 <= e.score <= 1.0 for e in events)


PARAGRAPH = (
    "Life on the space station follows a careful routine. Every morning the crew reviews "
    "the plan for the day with the control center. Most of the time is spent on science "
    "experiments, maintenance, and exercise. In the evening there is a little free time to "
    "call family, read, or simply look out of the window at the Earth below."
)


@pytest.mark.media
def test_emphasis_fires_on_a_loud_burst_but_not_on_steady_speech(
    tools: Tools, tmp_path: Path
) -> None:
    raw = synthesize_speech(PARAGRAPH, tmp_path / "steady_raw.wav", voice="male")
    steady = concat_audio(tools, [raw], tmp_path / "steady.wav", gap_s=0.5)
    data, sr = sf.read(str(steady), dtype="float32")
    burst = (10.0, 11.0)
    loud = data.copy()
    a, b = int(burst[0] * sr), int(burst[1] * sr)
    loud[a:b] = np.clip(loud[a:b] * 3.5, -1.0, 1.0)
    loud_path = tmp_path / "burst.wav"
    sf.write(str(loud_path), loud, sr, subtype="PCM_16")

    def detect(path: Path) -> list[tuple[float, float]]:
        regions = detect_speech(path, VadConfig()).regions
        rms_db, _, f0 = analyze_curves(path, regions, 0.1, pitch=True)
        mask = speech_mask(regions, len(rms_db), 0.1)
        return [(e.start, e.end) for e in emphasis_events(rms_db, f0, mask, 0.1, 2.0)]

    assert detect(steady) == []
    fired = detect(loud_path)
    assert fired, "loud burst not detected"
    assert any(s < burst[1] and e > burst[0] for s, e in fired)
    assert all(s < burst[1] + 0.5 and e > burst[0] - 0.5 for s, e in fired)
