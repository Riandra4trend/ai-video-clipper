"""Shared schema primitives.

Conventions used by every artifact:
- Times are seconds (float) on the *source* timeline unless a field says ``clip_*``.
- Word and sentence references are integer indices into the Layer-0 transcript
  (``Transcript.words``) and Layer-1 structure (``StructuredContext.sentences``).
  Ranges are half-open: ``[start, end)``.
- Artifacts are stored as JSON next to a stage ``manifest.json``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Model(BaseModel):
    """Base for persisted artifacts: unknown fields are rejected so hand edits fail loudly."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class LenientModel(BaseModel):
    """Base for LLM responses: unknown fields are ignored instead of failing validation."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class Span(Model):
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Length of the intersection of two intervals (0 when disjoint)."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Temporal intersection-over-union of two intervals."""
    inter = overlap(a_start, a_end, b_start, b_end)
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def shared_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Share of the *shorter* interval covered by the other one: how much of a clip a viewer
    would watch twice. Always >= IoU, so it also flags long clips with a partial overlap."""
    shorter = min(a_end - a_start, b_end - b_start)
    return overlap(a_start, a_end, b_start, b_end) / shorter if shorter > 0 else 0.0


def fmt_ts(seconds: float) -> str:
    """Compact ``MM:SS.s`` / ``H:MM:SS.s`` timestamp for prompts and reports."""
    seconds = max(0.0, seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours >= 1:
        return f"{int(hours)}:{int(minutes):02d}:{secs:04.1f}"
    return f"{int(minutes):02d}:{secs:04.1f}"
