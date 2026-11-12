"""Usage, cost and resource accounting."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from clipper.schemas.common import Model


class TokenUsage(Model):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = Field(
        default=None,
        description="Client-reported API-equivalent estimate; subscription plans are not billed",
    )


CallStatus = Literal["ok", "invalid", "error", "quota", "budget"]


class LLMCallRecord(Model):
    key: str = Field(description="Cache key (sha256 of backend/model/schema/prompt)")
    job_id: str | None
    source_id: str | None
    task: str
    backend: str
    model: str | None
    prompt_chars: int
    est_prompt_tokens: int
    usage: TokenUsage
    duration_s: float
    cache_hit: bool
    attempts: int
    status: CallStatus
    error: str | None = None
    created_at: datetime


class ResourceStats(Model):
    cpu_percent_avg: float | None = None
    cpu_percent_max: float | None = None
    rss_mb_max: float | None = None
    gpu_util_avg: float | None = None
    gpu_mem_mb_max: float | None = None
    samples: int = 0


class StageRunRecord(Model):
    stage: str
    scope: Literal["source", "job"]
    owner_id: str
    fingerprint: str
    cache_hit: bool
    status: Literal["ok", "error"]
    started_at: datetime
    duration_s: float
    resources: ResourceStats = Field(default_factory=ResourceStats)
    error: str | None = None
