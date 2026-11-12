"""Audio evidence: loudness/emphasis curves and detected audio events."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from clipper.schemas.common import Model

AudioEventLabel = Literal[
    "laughter", "applause", "music", "cheering", "emphasis", "silence", "crosstalk"
]


class AudioEvent(Model):
    start: float
    end: float
    label: AudioEventLabel
    score: float = Field(description="Detector confidence or normalized strength 0..1")
    source: str = Field(description="Detector that produced the event (yamnet, energy, vad, ...)")


class AudioAnalysis(Model):
    """Frame-level curves (one value per ``hop_s``) plus sparse events.

    Audio features support discovery/editing; they never decide clip quality on their own.
    """

    schema_version: int = 1
    hop_s: float
    rms_db: list[float] = Field(description="Short-term RMS level in dBFS per hop")
    onset: list[float] = Field(description="Onset strength normalized to 0..1 per hop")
    pitch_hz: list[float] = Field(
        default_factory=list, description="F0 estimate per hop (0 = unvoiced); may be empty"
    )
    speech_rate: list[float] = Field(
        default_factory=list, description="Words per second in a sliding window, per hop"
    )
    loudness_mean_db: float
    loudness_p95_db: float
    events: list[AudioEvent] = Field(default_factory=list)
    event_detector: str = Field(description="'yamnet' when audio tagging ran, else 'energy-only'")
    notes: list[str] = Field(default_factory=list)
