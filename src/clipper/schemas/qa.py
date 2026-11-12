"""Automated QA results and targeted repairs for rendered clips."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from clipper.schemas.common import Model

QAIssue = Literal[
    "duration",
    "boundary_start",
    "boundary_end",
    "cut_off_speech",
    "subtitle_sync",
    "subtitle_accuracy",
    "subtitles_unverifiable",
    "black_frames",
    "corrupt",
    "loudness",
    "clipping",
    "unexpected_silence",
    "resolution",
    "subject_framing",
    "visual_info_outside",
    "narrative",
]


class QACheck(Model):
    name: QAIssue
    passed: bool
    severity: Literal["error", "warning"]
    message: str
    measured: dict[str, Any] = Field(default_factory=dict)


class RepairAction(Model):
    issue: QAIssue
    action: str = Field(description="What was changed (e.g. 'extend end to next pause')")
    attempt: int
    succeeded: bool
    details: dict[str, Any] = Field(default_factory=dict)


class QAReport(Model):
    schema_version: int = 1
    clip_id: str
    aspect: str
    output: str
    passed: bool
    checks: list[QACheck]
    repairs: list[RepairAction] = Field(default_factory=list)

    @property
    def failed(self) -> list[QACheck]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]
