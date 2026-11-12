"""Response shapes requested from the reasoning backend.

All fields are required (no defaults) so the generated JSON Schema is valid for strict
structured-output modes. Sentence ranges in answers are INCLUSIVE (natural for models);
callers convert to half-open ranges. Numeric ranges are clamped after validation.
"""

from __future__ import annotations

from typing import Literal

from clipper.schemas.common import LenientModel
from clipper.schemas.context import NarrativeKind


class LlmTopic(LenientModel):
    title: str
    start_sentence: int
    end_sentence: int
    summary: str
    subtopics: list[str]
    importance: float


class LlmUnit(LenientModel):
    ref: str
    kind: NarrativeKind
    start_sentence: int
    end_sentence: int
    summary: str
    importance: float
    depends_on: list[str]
    pays_off: list[str]
    standalone: bool


class LlmHighlight(LenientModel):
    start_sentence: int
    end_sentence: int
    reason: str
    strength: float


class LlmSpeaker(LenientModel):
    label: str
    role: str
    name: str | None


class GlobalMapAnswer(LenientModel):
    content_type: str
    summary: str
    main_topics: list[str]
    structure: str
    topics: list[LlmTopic]
    units: list[LlmUnit]
    highlights: list[LlmHighlight]
    speakers: list[LlmSpeaker]


class GlobalSummaryAnswer(LenientModel):
    content_type: str
    summary: str
    main_topics: list[str]
    structure: str
    speakers: list[LlmSpeaker]


class DiscoveryItem(LenientModel):
    candidate_id: str
    keep: bool
    priority: float
    reason: str
    start_sentence: int
    end_sentence: int


class DiscoveryAnswer(LenientModel):
    decisions: list[DiscoveryItem]


class MoreContext(LenientModel):
    before: int
    after: int
    reason: str


class LlmScores(LenientModel):
    hook: float
    standalone: float
    storytelling: float
    clarity: float
    audience: float
    visual: float
    novelty: float


class BrollIdea(LenientModel):
    start_sentence: int
    end_sentence: int
    query: str
    reason: str


LlmRejection = Literal[
    "missing_context",
    "incomplete_explanation",
    "cut_off_ending",
    "misrepresentation",
    "visual_info_missing",
    "avoid_topic",
    "low_score",
]


class VerifyAnswer(LenientModel):
    verdict: Literal["approve", "reject", "need_more_context"]
    more_context: MoreContext
    start_sentence: int
    end_sentence: int
    scores: LlmScores
    title: str
    hook_text: str
    description: str
    reasons: list[str]
    rejection_codes: list[LlmRejection]
    context_dependencies: list[str]
    misrepresentation_risk: float
    confidence: float
    editing_notes: list[str]
    broll: list[BrollIdea]
    hashtags: list[str]
