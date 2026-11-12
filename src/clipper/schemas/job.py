"""Job specification and human review overrides."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from clipper.schemas.common import Model
from clipper.schemas.edl import LayoutKind


class JobSpec(Model):
    """A job = one source video + one editorial configuration snapshot."""

    schema_version: int = 1
    job_id: str
    source_id: str
    created_at: datetime
    updated_at: datetime
    config: dict[str, Any] = Field(description="AppConfig snapshot used by this job")


class ClipReview(Model):
    decision: Literal["approve", "reject"] | None = None
    start: float | None = Field(default=None, description="Override start (source s)")
    end: float | None = Field(default=None, description="Override end (source s)")
    title: str | None = None
    hook_text: str | None = None
    layouts: dict[str, LayoutKind] = Field(
        default_factory=dict, description="Per-aspect layout override, e.g. {'9:16': 'fit'}"
    )
    notes: str | None = None


class ManualClip(Model):
    clip_id: str
    start: float
    end: float
    title: str | None = None


class ReviewFile(Model):
    """Human edits applied on top of AI decisions (jobs/<id>/review.json)."""

    schema_version: int = 1
    clips: dict[str, ClipReview] = Field(default_factory=dict)
    manual: list[ManualClip] = Field(default_factory=list)
