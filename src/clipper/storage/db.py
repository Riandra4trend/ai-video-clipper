"""SQLite registry: sources, jobs, stage runs, LLM calls and the LLM response cache.

JSON files hold the artifacts; SQLite holds the index plus usage accounting so reports
and cache lookups do not need to scan the filesystem.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clipper.schemas.usage import LLMCallRecord, StageRunRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS file_hashes (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    path TEXT NOT NULL,
    duration REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stage_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stage TEXT NOT NULL,
    scope TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    job_id TEXT,
    fingerprint TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    duration_s REAL NOT NULL,
    resources TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS ix_stage_runs_job ON stage_runs(job_id);
CREATE INDEX IF NOT EXISTS ix_stage_runs_owner ON stage_runs(owner_id);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL,
    job_id TEXT,
    source_id TEXT,
    task TEXT NOT NULL,
    backend TEXT NOT NULL,
    model TEXT,
    prompt_chars INTEGER NOT NULL,
    est_prompt_tokens INTEGER NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cached_input_tokens INTEGER,
    reasoning_tokens INTEGER,
    cost_usd REAL,
    duration_s REAL NOT NULL,
    cache_hit INTEGER NOT NULL,
    attempts INTEGER NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_llm_calls_job ON llm_calls(job_id);
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    backend TEXT NOT NULL,
    model TEXT,
    task TEXT NOT NULL,
    response TEXT NOT NULL,
    usage TEXT,
    created_at TEXT NOT NULL
);
"""


def utcnow() -> datetime:
    return datetime.now(UTC)


class Registry:
    """Thread-safe wrapper around one SQLite connection (WAL mode)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    # ------------------------------------------------------------ file hashes

    def cached_hash(self, path: str, size: int, mtime_ns: int) -> str | None:
        rows = self.query(
            "SELECT sha256 FROM file_hashes WHERE path=? AND size=? AND mtime_ns=?",
            (path, size, mtime_ns),
        )
        return str(rows[0]["sha256"]) if rows else None

    def store_hash(self, path: str, size: int, mtime_ns: int, sha256: str) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO file_hashes(path, size, mtime_ns, sha256) VALUES(?,?,?,?)",
                (path, size, mtime_ns, sha256),
            )

    # ------------------------------------------------------------ sources / jobs

    def upsert_source(self, source_id: str, sha256: str, path: str, duration: float) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO sources(source_id, sha256, path, duration, created_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(source_id) DO UPDATE SET path=excluded.path",
                (source_id, sha256, path, duration, utcnow().isoformat()),
            )

    def upsert_job(self, job_id: str, source_id: str) -> None:
        now = utcnow().isoformat()
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO jobs(job_id, source_id, created_at, updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(job_id) DO UPDATE SET updated_at=excluded.updated_at",
                (job_id, source_id, now, now),
            )

    def list_jobs(self) -> list[sqlite3.Row]:
        return self.query(
            "SELECT j.job_id, j.source_id, j.created_at, j.updated_at, s.path, s.duration "
            "FROM jobs j JOIN sources s USING(source_id) ORDER BY j.updated_at DESC"
        )

    # ------------------------------------------------------------ stage runs

    def record_stage_run(self, rec: StageRunRecord, job_id: str | None) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO stage_runs(stage, scope, owner_id, job_id, fingerprint, cache_hit, "
                "status, started_at, duration_s, resources, error) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rec.stage,
                    rec.scope,
                    rec.owner_id,
                    job_id,
                    rec.fingerprint,
                    int(rec.cache_hit),
                    rec.status,
                    rec.started_at.isoformat(),
                    rec.duration_s,
                    rec.resources.model_dump_json(),
                    rec.error,
                ),
            )

    # ------------------------------------------------------------ LLM accounting

    def record_llm_call(self, rec: LLMCallRecord) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO llm_calls(key, job_id, source_id, task, backend, model, prompt_chars, "
                "est_prompt_tokens, input_tokens, output_tokens, cached_input_tokens, "
                "reasoning_tokens, cost_usd, duration_s, cache_hit, attempts, status, error, "
                "created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rec.key,
                    rec.job_id,
                    rec.source_id,
                    rec.task,
                    rec.backend,
                    rec.model,
                    rec.prompt_chars,
                    rec.est_prompt_tokens,
                    rec.usage.input_tokens,
                    rec.usage.output_tokens,
                    rec.usage.cached_input_tokens,
                    rec.usage.reasoning_tokens,
                    rec.usage.cost_usd,
                    rec.duration_s,
                    int(rec.cache_hit),
                    rec.attempts,
                    rec.status,
                    rec.error,
                    rec.created_at.isoformat(),
                ),
            )

    def cache_get(self, key: str) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
        rows = self.query("SELECT response, usage FROM llm_cache WHERE key=?", (key,))
        if not rows:
            return None
        usage = json.loads(rows[0]["usage"]) if rows[0]["usage"] else None
        return json.loads(rows[0]["response"]), usage

    def cache_put(
        self,
        key: str,
        backend: str,
        model: str | None,
        task: str,
        response: dict[str, Any],
        usage: dict[str, Any] | None,
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache(key, backend, model, task, response, usage, "
                "created_at) VALUES(?,?,?,?,?,?,?)",
                (
                    key,
                    backend,
                    model,
                    task,
                    json.dumps(response, ensure_ascii=False),
                    json.dumps(usage) if usage is not None else None,
                    utcnow().isoformat(),
                ),
            )

    def job_llm_usage(self, job_id: str) -> tuple[int, int]:
        """(non-cached calls, prompt chars) already spent by a job - used for budgets."""
        rows = self.query(
            "SELECT COUNT(*) AS n, COALESCE(SUM(prompt_chars),0) AS chars FROM llm_calls "
            "WHERE job_id=? AND cache_hit=0 AND status IN ('ok','invalid')",
            (job_id,),
        )
        return int(rows[0]["n"]), int(rows[0]["chars"])
