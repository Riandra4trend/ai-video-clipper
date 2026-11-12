"""Filesystem layout.

workspace/
  clipper.db                         SQLite registry + LLM cache
  downloads/                         videos fetched from URLs (yt-dlp), reused per video id
  sources/<source_id>/source.json    evidence & semantic stages (shared by all jobs)
  sources/<source_id>/stages/<stage>/<fingerprint>/
  jobs/<job_id>/job.json             config snapshot
  jobs/<job_id>/review.json          human overrides (optional)
  jobs/<job_id>/stages/<stage>/<fingerprint>/
  jobs/<job_id>/exports/<clip_id>/   final MP4 + subtitles + metadata
"""

from __future__ import annotations

import re
import secrets
from datetime import UTC, datetime
from pathlib import Path

from clipper.errors import ClipperError
from clipper.schemas.job import JobSpec, ReviewFile
from clipper.schemas.media import SourceVideo
from clipper.storage.db import Registry
from clipper.storage.io import read_model, write_model

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_len: int = 40) -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "item"


def aspect_slug(aspect: str) -> str:
    return aspect.replace(":", "x")


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._db: Registry | None = None

    @property
    def db(self) -> Registry:
        if self._db is None:
            self._db = Registry(self.root / "clipper.db")
        return self._db

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    # ------------------------------------------------------------ sources

    def source_dir(self, source_id: str) -> Path:
        return self.root / "sources" / source_id

    def source_json(self, source_id: str) -> Path:
        return self.source_dir(source_id) / "source.json"

    def save_source(self, source: SourceVideo) -> None:
        write_model(self.source_json(source.source_id), source)
        self.db.upsert_source(source.source_id, source.sha256, source.path, source.duration)

    def load_source(self, source_id: str) -> SourceVideo:
        path = self.source_json(source_id)
        if not path.is_file():
            raise ClipperError(f"unknown source {source_id!r} (no {path})")
        return read_model(path, SourceVideo)

    # ------------------------------------------------------------ jobs

    def job_dir(self, job_id: str) -> Path:
        return self.root / "jobs" / job_id

    def new_job_id(self, source: SourceVideo) -> str:
        stem = slugify(Path(source.path).stem, 24)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        return f"{stem}-{stamp}-{secrets.token_hex(2)}"

    def save_job(self, job: JobSpec) -> None:
        write_model(self.job_dir(job.job_id) / "job.json", job)
        self.db.upsert_job(job.job_id, job.source_id)

    def load_job(self, job_id: str) -> JobSpec:
        path = self.job_dir(job_id) / "job.json"
        if not path.is_file():
            raise ClipperError(f"unknown job {job_id!r} (no {path})")
        return read_model(path, JobSpec)

    def review_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "review.json"

    def load_review(self, job_id: str) -> ReviewFile:
        path = self.review_path(job_id)
        return read_model(path, ReviewFile) if path.is_file() else ReviewFile()

    def save_review(self, job_id: str, review: ReviewFile) -> None:
        write_model(self.review_path(job_id), review)

    def exports_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "exports"

    def resolve_job_id(self, prefix: str) -> str:
        """Accept a full job id or a unique prefix; 'latest' picks the newest job."""
        jobs_root = self.root / "jobs"
        candidates = sorted(p.name for p in jobs_root.iterdir()) if jobs_root.is_dir() else []
        if prefix == "latest":
            rows = self.db.list_jobs()
            if not rows:
                raise ClipperError("no jobs in workspace")
            return str(rows[0]["job_id"])
        if prefix in candidates:
            return prefix
        matches = [c for c in candidates if c.startswith(prefix)]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ClipperError(f"no job matches {prefix!r}")
        raise ClipperError(f"ambiguous job prefix {prefix!r}: {', '.join(matches[:5])}")
