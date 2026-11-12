"""Wiring helpers: register a source video, create/load jobs, build pipelines."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clipper.config import AppConfig
from clipper.errors import ClipperError
from clipper.media.ffmpeg import build_source, find_tools
from clipper.pipeline.registry import LazyStages
from clipper.pipeline.stage import Pipeline, RunContext
from clipper.schemas.job import JobSpec
from clipper.schemas.media import SourceVideo
from clipper.storage.io import sha256_file
from clipper.storage.workspace import Workspace

log = logging.getLogger(__name__)


def open_workspace(cfg: AppConfig) -> Workspace:
    return Workspace(cfg.workspace_dir)


def hash_source(ws: Workspace, path: Path) -> str:
    """SHA-256 of the file, memoized by (path, size, mtime) in the registry."""
    resolved = path.resolve()
    stat = resolved.stat()
    cached = ws.db.cached_hash(str(resolved), stat.st_size, stat.st_mtime_ns)
    if cached:
        return cached
    log.info("hashing %s (%.1f MB)", resolved.name, stat.st_size / 1e6)
    digest = sha256_file(resolved)
    ws.db.store_hash(str(resolved), stat.st_size, stat.st_mtime_ns, digest)
    return digest


def register_source(
    ws: Workspace, cfg: AppConfig, video: Path, user_metadata: dict[str, Any] | None = None
) -> SourceVideo:
    """Hash + probe a video and persist ``source.json`` (idempotent per content hash)."""
    if not video.is_file():
        raise ClipperError(f"video not found: {video}")
    digest = hash_source(ws, video)
    source_id = digest[:16]
    if ws.source_json(source_id).is_file():
        existing = ws.load_source(source_id)
        changed = existing.path != str(video.resolve())
        if user_metadata and user_metadata != existing.user_metadata:
            existing = existing.model_copy(update={"user_metadata": user_metadata})
            changed = True
        if changed:
            existing = existing.model_copy(update={"path": str(video.resolve())})
            ws.save_source(existing)
        return existing
    source = build_source(find_tools(cfg.tools), video, digest, user_metadata)
    ws.save_source(source)
    return source


def create_job(
    ws: Workspace, source: SourceVideo, cfg: AppConfig, job_id: str | None = None
) -> JobSpec:
    now = datetime.now(UTC)
    job = JobSpec(
        job_id=job_id or ws.new_job_id(source),
        source_id=source.source_id,
        created_at=now,
        updated_at=now,
        config=cfg.model_dump(mode="json"),
    )
    ws.save_job(job)
    return job


def update_job_config(ws: Workspace, job: JobSpec, cfg: AppConfig) -> JobSpec:
    updated = job.model_copy(
        update={"config": cfg.model_dump(mode="json"), "updated_at": datetime.now(UTC)}
    )
    ws.save_job(updated)
    return updated


def job_config(job: JobSpec) -> AppConfig:
    return AppConfig.model_validate(job.config)


def make_pipeline(
    ws: Workspace,
    cfg: AppConfig,
    source: SourceVideo,
    job: JobSpec | None = None,
    force: frozenset[str] = frozenset(),
) -> Pipeline:
    ctx = RunContext(cfg=cfg, ws=ws, source=source, job=job, force=force)
    return Pipeline(ctx, LazyStages())
