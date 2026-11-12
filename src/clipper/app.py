"""Service layer used by the CLI: open/create jobs, apply overrides, run stage targets."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clipper.config import AppConfig, merge_snapshot_overrides
from clipper.errors import ClipperError
from clipper.media.download import download_video, is_url
from clipper.pipeline.factory import (
    create_job,
    job_config,
    make_pipeline,
    open_workspace,
    register_source,
    update_job_config,
)
from clipper.pipeline.registry import ALL_STAGES, CONTEXT_STAGES, EVIDENCE_STAGES
from clipper.pipeline.stage import Pipeline, StageOutput
from clipper.schemas.job import JobSpec
from clipper.schemas.media import SourceVideo
from clipper.storage.workspace import Workspace

log = logging.getLogger(__name__)


@dataclass
class Session:
    cfg: AppConfig
    ws: Workspace
    source: SourceVideo
    job: JobSpec | None
    pipeline: Pipeline

    def close(self) -> None:
        self.ws.close()


def new_session(
    video: str | Path,
    cfg: AppConfig,
    *,
    user_metadata: dict[str, Any] | None = None,
    with_job: bool = True,
    force: frozenset[str] = frozenset(),
) -> Session:
    """``video``: a local file, or a URL that is downloaded once into the workspace; the page's
    metadata (title, channel, description) fills in whatever the user did not set."""
    metadata = dict(user_metadata or {})
    if isinstance(video, str) and is_url(video):
        download = download_video(video, cfg)
        video, metadata = download.path, {**download.metadata, **metadata}
    ws = open_workspace(cfg)
    source = register_source(ws, cfg, Path(video), metadata)
    job = create_job(ws, source, cfg) if with_job else None
    return Session(cfg, ws, source, job, make_pipeline(ws, cfg, source, job, force))


def open_session(
    base_cfg: AppConfig,
    job_ref: str,
    overrides: dict[str, Any] | None = None,
    force: frozenset[str] = frozenset(),
) -> Session:
    """Load a job (its config snapshot is the source of truth) and apply ``overrides``."""
    ws = open_workspace(base_cfg)
    job = ws.load_job(ws.resolve_job_id(job_ref))
    cfg = job_config(job)
    if overrides:
        merged = merge_snapshot_overrides(cfg.model_dump(mode="json"), overrides)
        new_cfg = AppConfig.model_validate(merged)
        if new_cfg != cfg:
            job = update_job_config(ws, job, new_cfg)
            cfg = new_cfg
    source = ws.load_source(job.source_id)
    if not Path(source.path).is_file():
        raise ClipperError(f"source video moved or deleted: {source.path}")
    return Session(cfg, ws, source, job, make_pipeline(ws, cfg, source, job, force))


def run_until(session: Session, target: str) -> dict[str, StageOutput]:
    if target not in ALL_STAGES:
        raise ClipperError(f"unknown stage {target!r}; choose from {', '.join(ALL_STAGES)}")
    outputs: dict[str, StageOutput] = {}
    for name in session.pipeline.order([target]):
        outputs[name] = session.pipeline.ensure(name)
    return outputs


def analysis_targets() -> list[str]:
    return [*EVIDENCE_STAGES, *CONTEXT_STAGES]


def cached_output(session: Session, stage: str) -> StageOutput | None:
    """Output of ``stage`` for the session's current config if already computed."""
    if not session.pipeline.is_cached(stage):
        return None
    return session.pipeline.ensure(stage)
