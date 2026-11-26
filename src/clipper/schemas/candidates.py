"""Candidate funnel: heuristic prefilter -> AI discovery -> deep verification -> ranking."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from clipper.schemas.common import Model

CRITERIA = ("hook", "standalone", "storytelling", "clarity", "audience", "visual", "novelty")

RejectionCode = Literal[
    "missing_context",
    "incomplete_explanation",
    "cut_off_ending",
    "cut_off_start",
    "misrepresentation",
    "subtitles_unverifiable",
    "visual_info_missing",
    "duplicate",
    "avoid_topic",
    "too_short",
    "too_long",
    "low_score",
    "not_verified",
    "human_rejected",
]


class CandidateFeatures(Model):
    """Deterministic local signals, each normalized to 0..1."""

    hook: float = 0.0
    completeness: float = 0.0
    coherence: float = 0.0
    qa_structure: float = 0.0
    energy: float = 0.0
    audio_events: float = 0.0
    speech_density: float = 0.0
    face_presence: float = 0.0
    screen_content: float = 0.0
    semantic_hint: float = Field(default=0.0, description="Overlap with Layer-2 highlights/units")
    topic_priority: float = 0.0
    duration_fit: float = 0.0
    dependency_risk: float = Field(default=0.0, description="Higher = more likely needs context")
    replay_interest: float = Field(default=0.0, ge=0, le=1)


class Candidate(Model):
    id: str
    start: float
    end: float
    sentence_start: int
    sentence_end: int
    topic_id: str | None = None
    unit_ids: list[str] = Field(default_factory=list)
    origin: list[str] = Field(
        description="heuristic | semantic_highlight | narrative_unit | manual"
    )
    features: CandidateFeatures
    heuristic_score: float
    flags: list[str] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


class CandidateSet(Model):
    schema_version: int = 1
    candidates: list[Candidate]
    windows_considered: int


class CriterionScores(Model):
    """0..10 scores per editorial criterion (see CRITERIA)."""

    hook: float = Field(ge=0, le=10)
    standalone: float = Field(ge=0, le=10)
    storytelling: float = Field(ge=0, le=10)
    clarity: float = Field(ge=0, le=10)
    audience: float = Field(ge=0, le=10)
    visual: float = Field(ge=0, le=10)
    novelty: float = Field(ge=0, le=10)

    def weighted(self, weights: dict[str, float]) -> float:
        total = sum(weights.values()) or 1.0
        return sum(float(getattr(self, k)) * w for k, w in weights.items()) / total


class DiscoveryDecision(Model):
    candidate_id: str
    keep: bool
    priority: float = Field(ge=0, le=10, description="Quick editorial potential estimate")
    reason: str
    sentence_start: int
    sentence_end: int


class DiscoveryResult(Model):
    schema_version: int = 1
    decisions: list[DiscoveryDecision]
    shortlisted: list[str]
    decision_source: Literal["llm", "heuristic"]


class BrollRef(Model):
    sentence_start: int
    sentence_end: int
    query: str
    reason: str


class Verification(Model):
    candidate_id: str
    verdict: Literal["approve", "reject"]
    scores: CriterionScores
    sentence_start: int = Field(description="Refined first sentence (inclusive)")
    sentence_end: int = Field(description="Refined last sentence (exclusive)")
    start: float = Field(description="Word-snapped start time")
    end: float = Field(description="Word-snapped end time")
    title: str
    hook_text: str = Field(description="Opening hook line to overlay/caption, may be empty")
    description: str = ""
    reasons: list[str]
    rejection_codes: list[RejectionCode] = Field(default_factory=list)
    context_dependencies: list[str] = Field(default_factory=list)
    misrepresentation_risk: float = Field(ge=0, le=1, default=0.0)
    confidence: float = Field(ge=0, le=1)
    expansions: int = 0
    editing_notes: list[str] = Field(default_factory=list)
    broll: list[BrollRef] = Field(default_factory=list)
    hashtags: list[str] = Field(default_factory=list)
    decision_source: Literal["llm", "heuristic"]
    context_chars: int = 0
    llm_keys: list[str] = Field(default_factory=list, description="LLM cache keys used")


class VerificationSet(Model):
    schema_version: int = 1
    verifications: list[Verification]
    unverified: list[str] = Field(
        default_factory=list, description="Candidates skipped (budget/usage limit)"
    )


class RankedClip(Model):
    clip_id: str
    candidate_id: str
    rank: int
    final_score: float
    breakdown: dict[str, float]
    status: Literal["selected", "backup", "rejected"]
    rejection_codes: list[RejectionCode] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class Selection(Model):
    schema_version: int = 1
    weights: dict[str, float]
    clips: list[RankedClip]
    funnel: dict[str, int] = Field(description="Counts per funnel stage")
