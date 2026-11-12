"""Context engine layers 1-4.

Layer 0 (raw evidence) lives in transcript/visual/audio/media schemas and is never rewritten.
Layer 1 ``StructuredContext`` references Layer 0 by index instead of copying it.
Layer 2 ``GlobalContext`` is the semantic map of the whole video.
Layer 3 ``EditorialProfile`` holds user/channel requirements.
Layer 4 ``ContextPack`` is the minimal evidence bundle for one decision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from clipper.schemas.common import Model

# ---------------------------------------------------------------- Layer 1


class Sentence(Model):
    i: int
    start: float
    end: float
    word_start: int = Field(description="First word index (inclusive)")
    word_end: int = Field(description="Last word index (exclusive)")
    text: str = Field(description="Normalized sentence text")
    speaker: str | None = None
    speaker_confidence: float | None = Field(
        default=None, description="Share of the sentence covered by the assigned speaker turn"
    )
    is_question: bool = False
    terminal: bool = Field(description="Ends with terminal punctuation (. ? ! ...)")
    low_conf_words: int = Field(default=0, description="Words with ASR prob < 0.5")
    scene: int | None = Field(default=None, description="Scene index at the sentence midpoint")
    events: list[int] = Field(
        default_factory=list, description="Indices into AudioAnalysis.events overlapping it"
    )


class Paragraph(Model):
    i: int
    start: float
    end: float
    sentence_start: int
    sentence_end: int
    speaker: str | None = None


class Pause(Model):
    start: float
    end: float
    after_word: int = Field(description="Index of the word preceding the pause")

    @property
    def duration(self) -> float:
        return self.end - self.start


class SpeakerRun(Model):
    word_start: int
    word_end: int
    speaker: str


class SpeakerStats(Model):
    label: str
    talk_time: float
    words: int
    turns: int
    face_track: int | None = Field(default=None, description="Mapped FaceTrack.id, if any")


class TopicSegment(Model):
    id: str
    sentence_start: int
    sentence_end: int
    start: float
    end: float
    keywords: list[str] = Field(default_factory=list)
    title: str | None = None
    summary: str | None = None


class StructuredContext(Model):
    schema_version: int = 1
    language: str
    sentences: list[Sentence]
    paragraphs: list[Paragraph]
    pauses: list[Pause]
    speaker_runs: list[SpeakerRun]
    speakers: list[SpeakerStats]
    topics: list[TopicSegment] = Field(description="Lexical (TextTiling-style) topic segments")
    diarization_reliable: bool = Field(
        description="False when diarization is disabled or looked unreliable"
    )


# ---------------------------------------------------------------- Layer 2

NarrativeKind = Literal[
    "story",
    "question",
    "answer",
    "claim",
    "explanation",
    "example",
    "insight",
    "joke",
    "conclusion",
    "debate",
    "other",
]


class NarrativeUnit(Model):
    id: str
    kind: NarrativeKind
    sentence_start: int
    sentence_end: int
    summary: str
    importance: float = Field(ge=0.0, le=1.0)
    depends_on: list[str] = Field(
        default_factory=list, description="Unit ids that must be understood first (setup)"
    )
    pays_off: list[str] = Field(
        default_factory=list, description="Unit ids whose setup this unit resolves"
    )
    standalone: bool = Field(description="Understandable without other units")


class HighlightHint(Model):
    sentence_start: int
    sentence_end: int
    reason: str
    strength: float = Field(ge=0.0, le=1.0)


class SpeakerRole(Model):
    label: str
    role: str = Field(description="host, guest, interviewer, presenter, audience, unknown...")
    name: str | None = Field(default=None, description="Only if stated in the video")


class SemanticTopic(Model):
    id: str
    title: str
    sentence_start: int
    sentence_end: int
    summary: str
    subtopics: list[str] = Field(default_factory=list)
    importance: float = Field(ge=0.0, le=1.0)


class GlobalContext(Model):
    schema_version: int = 1
    source: Literal["llm", "heuristic"]
    backend: str
    model: str | None = None
    content_type: str = Field(description="podcast, interview, webinar, lecture, ...")
    summary: str
    main_topics: list[str]
    structure: str = Field(description="One-paragraph description of the conversation flow")
    topics: list[SemanticTopic]
    units: list[NarrativeUnit]
    highlights: list[HighlightHint]
    speakers: list[SpeakerRole] = Field(default_factory=list)
    chunks: int = Field(default=1, description="Transcript chunks used to build the map")


# ---------------------------------------------------------------- Layer 3


class ClipDuration(Model):
    min: float = 20.0
    target: float = 45.0
    max: float = 90.0


class EditorialProfile(Model):
    """User/channel editorial requirements. Changing it never re-runs extraction."""

    name: str = "default"
    target_audience: str = "general audience interested in the video's subject"
    content_category: str | None = None
    platforms: list[str] = Field(
        default_factory=lambda: ["tiktok", "instagram_reels", "youtube_shorts", "youtube"]
    )
    clip_duration: ClipDuration = Field(default_factory=ClipDuration)
    tone: str | None = None
    brand_name: str | None = None
    brand_description: str | None = None
    topics_prioritize: list[str] = Field(default_factory=list)
    topics_avoid: list[str] = Field(default_factory=list)
    instructions: str | None = Field(default=None, description="Free-form editorial instructions")
    output_language: str | None = Field(
        default=None, description="Language for titles/hooks; default = transcript language"
    )
    speaker_names: dict[str, str] = Field(
        default_factory=dict, description="Diarization label -> display name (e.g. SPEAKER_00)"
    )


# ---------------------------------------------------------------- Layer 4


class ContextPack(Model):
    """Exactly the evidence needed to judge one candidate, with traceable references."""

    candidate_id: str
    level: int = Field(description="Number of progressive expansions applied")
    core_sentences: tuple[int, int]
    before_sentences: tuple[int, int]
    after_sentences: tuple[int, int]
    topic_ids: list[str] = Field(default_factory=list)
    unit_ids: list[str] = Field(default_factory=list)
    keyframe_times: list[float] = Field(default_factory=list)
    event_ids: list[int] = Field(default_factory=list)
    dependency_flags: list[str] = Field(
        default_factory=list, description="Locally detected context dependencies"
    )
    text: str = Field(description="Rendered prompt section")
    chars: int
    est_tokens: int
