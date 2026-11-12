"""Stage framework: content-addressed, resumable, cached processing steps.

A stage's fingerprint is ``sha256(name, version, source sha256, config slice, dep fingerprints)``.
Fingerprints depend only on configuration and upstream fingerprints, so the whole plan
(what will re-run, what is cached) is known before any work starts.

Outputs live in ``<owner>/stages/<name>/<fingerprint[:16]>/``; a stage writes into a temp
directory that is renamed into place only after ``manifest.json`` is complete, so an
interrupted run never leaves a half-written cache entry (resumability).
"""

from __future__ import annotations

import logging
import shutil
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar

from pydantic import BaseModel, Field

from clipper.config import AppConfig
from clipper.errors import ClipperError, StageError
from clipper.pipeline.monitor import ResourceMonitor
from clipper.schemas.common import Model
from clipper.schemas.job import JobSpec
from clipper.schemas.media import SourceVideo
from clipper.schemas.usage import ResourceStats, StageRunRecord
from clipper.storage.io import canonical_json, read_model, sha256_text, write_json, write_model
from clipper.storage.workspace import Workspace

if TYPE_CHECKING:
    from clipper.reasoning.engine import ReasoningEngine

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
ScopeName = Literal["source", "job"]


class StageManifest(Model):
    schema_version: int = 1
    stage: str
    version: str
    scope: ScopeName
    owner_id: str
    fingerprint: str
    created_at: datetime
    duration_s: float
    config: Any = None
    inputs: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    resources: ResourceStats = Field(default_factory=ResourceStats)


@dataclass
class StageOutput:
    stage: str
    fingerprint: str
    dir: Path
    manifest: StageManifest
    cache_hit: bool

    def path(self, name: str) -> Path:
        return self.dir / name

    def load(self, name: str, model_type: type[T]) -> T:
        return read_model(self.dir / name, model_type)


@dataclass
class RunContext:
    cfg: AppConfig
    ws: Workspace
    source: SourceVideo
    job: JobSpec | None = None
    force: frozenset[str] = frozenset()
    _engine: ReasoningEngine | None = field(default=None, repr=False)

    @property
    def job_id(self) -> str | None:
        return self.job.job_id if self.job else None

    def owner(self, scope: ScopeName) -> tuple[str, Path]:
        if scope == "source":
            return self.source.source_id, self.ws.source_dir(self.source.source_id)
        if self.job is None:
            raise ClipperError("job-scoped stage requested without a job")
        return self.job.job_id, self.ws.job_dir(self.job.job_id)

    @property
    def engine(self) -> ReasoningEngine:
        if self._engine is None:
            from clipper.reasoning.engine import ReasoningEngine

            self._engine = ReasoningEngine(
                self.cfg.reasoning,
                self.ws.db,
                job_id=self.job_id,
                source_id=self.source.source_id,
                workdir=self.ws.root / "llm",
            )
        return self._engine


class Stage(ABC):
    name: ClassVar[str]
    version: ClassVar[str]
    scope: ClassVar[ScopeName]
    deps: ClassVar[tuple[str, ...]] = ()
    description: ClassVar[str] = ""

    def config_slice(self, ctx: RunContext) -> Any:
        """The exact configuration this stage's output depends on (JSON-serializable)."""
        return None

    @abstractmethod
    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        """Produce artifacts in ``out_dir``; return summary metrics for the manifest."""


@dataclass
class PlanEntry:
    stage: str
    scope: ScopeName
    fingerprint: str
    cached: bool
    dir: Path


def _dump_slice(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {k: _dump_slice(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_dump_slice(v) for v in value]
    return value


class Pipeline:
    def __init__(self, ctx: RunContext, stages: Mapping[str, Stage]) -> None:
        self.ctx = ctx
        self.stages = stages
        self._fp_cache: dict[str, tuple[str, dict[str, str], Any]] = {}
        self._outputs: dict[str, StageOutput] = {}
        self.records: list[StageRunRecord] = []

    # ------------------------------------------------------------ planning

    def _stage(self, name: str) -> Stage:
        try:
            return self.stages[name]
        except KeyError as exc:
            raise ClipperError(f"unknown stage {name!r}") from exc

    def fingerprint(self, name: str) -> tuple[str, dict[str, str], Any]:
        if name in self._fp_cache:
            return self._fp_cache[name]
        stage = self._stage(name)
        dep_fps: dict[str, str] = {}
        for dep in stage.deps:
            if stage.scope == "source" and self._stage(dep).scope == "job":
                raise ClipperError(f"source stage {name} cannot depend on job stage {dep}")
            dep_fps[dep] = self.fingerprint(dep)[0]
        cfg_slice = _dump_slice(stage.config_slice(self.ctx))
        payload = {
            "stage": name,
            "version": stage.version,
            "source": self.ctx.source.sha256,
            "config": cfg_slice,
            "deps": dep_fps,
        }
        fp = sha256_text(canonical_json(payload))
        self._fp_cache[name] = (fp, dep_fps, cfg_slice)
        return self._fp_cache[name]

    def stage_dir(self, name: str) -> Path:
        stage = self._stage(name)
        fp = self.fingerprint(name)[0]
        _, owner_root = self.ctx.owner(stage.scope)
        return owner_root / "stages" / name / fp[:16]

    def is_cached(self, name: str) -> bool:
        return (self.stage_dir(name) / "manifest.json").is_file() and name not in self.ctx.force

    def order(self, targets: list[str]) -> list[str]:
        seen: list[str] = []

        def visit(n: str) -> None:
            if n in seen:
                return
            for dep in self._stage(n).deps:
                visit(dep)
            seen.append(n)

        for t in targets:
            visit(t)
        return seen

    def plan(self, targets: list[str]) -> list[PlanEntry]:
        return [
            PlanEntry(
                stage=n,
                scope=self._stage(n).scope,
                fingerprint=self.fingerprint(n)[0],
                cached=self.is_cached(n),
                dir=self.stage_dir(n),
            )
            for n in self.order(targets)
        ]

    def invalidate(self) -> None:
        """Forget computed fingerprints (call after mutating ctx.cfg)."""
        self._fp_cache.clear()
        self._outputs.clear()

    # ------------------------------------------------------------ execution

    def ensure(self, name: str) -> StageOutput:
        if name in self._outputs:
            return self._outputs[name]
        stage = self._stage(name)
        inputs = {dep: self.ensure(dep) for dep in stage.deps}
        fp, dep_fps, cfg_slice = self.fingerprint(name)
        owner_id, _ = self.ctx.owner(stage.scope)
        final_dir = self.stage_dir(name)
        manifest_path = final_dir / "manifest.json"

        if manifest_path.is_file() and name not in self.ctx.force:
            manifest = read_model(manifest_path, StageManifest)
            out = StageOutput(name, fp, final_dir, manifest, cache_hit=True)
            self._record(stage, owner_id, fp, True, "ok", datetime.now(UTC), 0.0, None, None)
            log.info("[cached] %s (%s)", name, fp[:8])
            self._outputs[name] = out
            return out

        tmp_dir = final_dir.parent / f".tmp-{fp[:16]}-{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        started = datetime.now(UTC)
        t0 = time.perf_counter()
        log.info("[run] %s (%s) %s", name, fp[:8], stage.description)
        monitor = ResourceMonitor()
        try:
            with monitor:
                metrics = stage.run(self.ctx, inputs, tmp_dir) or {}
        except BaseException as exc:
            duration = time.perf_counter() - t0
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._record(
                stage, owner_id, fp, False, "error", started, duration, monitor.stats, str(exc)
            )
            if isinstance(exc, ClipperError | KeyboardInterrupt):
                raise
            raise StageError(name, f"{type(exc).__name__}: {exc}") from exc
        duration = time.perf_counter() - t0
        manifest = StageManifest(
            stage=name,
            version=stage.version,
            scope=stage.scope,
            owner_id=owner_id,
            fingerprint=fp,
            created_at=started,
            duration_s=round(duration, 3),
            config=cfg_slice,
            inputs=dep_fps,
            metrics=metrics,
            resources=monitor.stats,
        )
        write_model(tmp_dir / "manifest.json", manifest)
        if final_dir.exists():
            shutil.rmtree(final_dir)
        tmp_dir.rename(final_dir)
        write_json(
            final_dir.parent / "latest.json",
            {"fingerprint": fp, "dir": final_dir.name, "updated_at": started.isoformat()},
        )
        self._record(stage, owner_id, fp, False, "ok", started, duration, monitor.stats, None)
        log.info("[done] %s in %.1fs", name, duration)
        out = StageOutput(name, fp, final_dir, manifest, cache_hit=False)
        self._outputs[name] = out
        return out

    def _record(
        self,
        stage: Stage,
        owner_id: str,
        fp: str,
        cache_hit: bool,
        status: Literal["ok", "error"],
        started: datetime,
        duration: float,
        resources: ResourceStats | None,
        error: str | None,
    ) -> None:
        rec = StageRunRecord(
            stage=stage.name,
            scope=stage.scope,
            owner_id=owner_id,
            fingerprint=fp,
            cache_hit=cache_hit,
            status=status,
            started_at=started,
            duration_s=round(duration, 3),
            resources=resources or ResourceStats(),
            error=error,
        )
        self.records.append(rec)
        self.ctx.ws.db.record_stage_run(rec, self.ctx.job_id)
