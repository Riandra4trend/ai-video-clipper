"""Speech evidence: raw ASR output (Layer 0), VAD, diarization."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from clipper.schemas.common import Model


class Word(Model):
    i: int = Field(description="Global word index (position in Transcript.words)")
    text: str = Field(description="Token text as emitted by ASR, surrounding whitespace stripped")
    start: float
    end: float
    prob: float = Field(ge=0.0, le=1.0, description="ASR word probability")


class AsrSegment(Model):
    id: int
    start: float
    end: float
    text: str
    word_start: int = Field(description="First word index (inclusive)")
    word_end: int = Field(description="Last word index (exclusive)")
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    temperature: float | None = None
    dropped: bool = Field(
        default=False, description="Flagged as a likely hallucination; its words are excluded"
    )


class Transcript(Model):
    """Original ASR output; never rewritten by later stages (source of truth)."""

    schema_version: int = 1
    backend: str
    model: str
    device: str
    compute_type: str
    language: str
    language_probability: float
    duration: float
    alignment: str = Field(description="Word-timing method, e.g. 'whisper-dtw' (faster-whisper)")
    options: dict[str, Any] = Field(default_factory=dict)
    segments: list[AsrSegment]
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


class SpeechRegion(Model):
    start: float
    end: float


class VadResult(Model):
    schema_version: int = 1
    backend: str = "silero-vad"
    threshold: float
    regions: list[SpeechRegion]
    speech_ratio: float = Field(description="Fraction of the source duration containing speech")


class SpeakerTurn(Model):
    start: float
    end: float
    speaker: str
    confidence: float | None = Field(
        default=None, description="Backend confidence when available; None means unknown"
    )


class Diarization(Model):
    """Speaker turns. Not ground truth: consumers must treat labels as uncertain."""

    schema_version: int = 1
    backend: str = Field(description="'sherpa-onnx', 'pyannote' or 'none'")
    model: str | None = None
    enabled: bool
    num_speakers: int
    turns: list[SpeakerTurn] = Field(default_factory=list)
    overlap_ratio: float = Field(default=0.0, description="Fraction of speech with >1 speaker")
    notes: list[str] = Field(default_factory=list, description="Uncertainty / fallback notes")
