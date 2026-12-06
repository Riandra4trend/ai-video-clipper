"""Durable run queue and editable editorial feedback, separate from pipeline cache data."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clipper.web.models import RunRequest


def now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, job_id TEXT UNIQUE, request TEXT NOT NULL,
                    title TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
                    stage TEXT NOT NULL DEFAULT 'queued', progress REAL NOT NULL DEFAULT 0,
                    clip_count INTEGER NOT NULL DEFAULT 0, error TEXT,
                    notice TEXT NOT NULL DEFAULT '', replay_available INTEGER NOT NULL DEFAULT 0,
                    feedback_used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    job_id TEXT NOT NULL, clip_id TEXT NOT NULL, stars INTEGER NOT NULL
                        CHECK(stars BETWEEN 1 AND 5), comment TEXT NOT NULL,
                    context TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(job_id, clip_id)
                );
            """)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def decode(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["request"] = json.loads(result["request"])
        result["replay_available"] = bool(result["replay_available"])
        return result

    def create(self, request: RunRequest) -> dict[str, Any]:
        run_id = uuid.uuid4().hex
        stamp = now()
        with self.connection() as db:
            db.execute(
                "INSERT INTO runs(id,request,title,created_at,updated_at) VALUES(?,?,?,?,?)",
                (run_id, request.model_dump_json(), "Video YouTube baru", stamp, stamp),
            )
        return self.get(run_id)

    def get(self, run_id: str) -> dict[str, Any]:
        with self.connection() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return self.decode(row)

    def list_runs(self) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [self.decode(row) for row in rows]

    def update(self, run_id: str, **values: Any) -> None:
        allowed = {
            "job_id",
            "title",
            "state",
            "stage",
            "progress",
            "clip_count",
            "error",
            "notice",
            "replay_available",
            "feedback_used",
        }
        if not values.keys() <= allowed:
            raise ValueError("Unknown run field")
        values["updated_at"] = now()
        with self.connection() as db:
            db.execute(
                "UPDATE runs SET " + ",".join(f"{k}=?" for k in values) + " WHERE id=?",
                (*values.values(), run_id),
            )

    def import_job(self, job_id: str, title: str, request: dict[str, Any], **values: Any) -> None:
        stamp = now()
        with self.connection() as db:
            cursor = db.execute(
                "INSERT OR IGNORE INTO runs(id,job_id,request,title,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?)",
                (job_id, job_id, json.dumps(request), title, stamp, stamp),
            )
        if cursor.rowcount:
            self.update(job_id, **values)

    def recover(self) -> None:
        with self.connection() as db:
            db.execute(
                "UPDATE runs SET state='interrupted', error=?, updated_at=? WHERE state='running'",
                ("Proses terhenti. Lanjutkan untuk memakai hasil yang sudah tersimpan.", now()),
            )

    def claim(self) -> dict[str, Any] | None:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM runs WHERE state='queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE runs SET state='running',updated_at=? WHERE id=?", (now(), row["id"])
            )
        return self.get(str(row["id"]))

    def retry(self, run_id: str) -> bool:
        with self.connection() as db:
            cursor = db.execute(
                "UPDATE runs SET state='queued',error=NULL,stage='queued',updated_at=? "
                "WHERE id=? AND state IN ('failed','interrupted','partial')",
                (now(), run_id),
            )
        return bool(cursor.rowcount)

    def rate(
        self, job_id: str, clip_id: str, stars: int, comment: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        stamp = now()
        with self.connection() as db:
            db.execute(
                "INSERT INTO feedback VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(job_id,clip_id) DO UPDATE SET stars=excluded.stars, "
                "comment=excluded.comment,context=excluded.context,updated_at=excluded.updated_at",
                (job_id, clip_id, stars, comment, json.dumps(context, ensure_ascii=False), stamp),
            )
        return {"stars": stars, "comment": comment, "updated_at": stamp}

    def rate_unrated(
        self,
        job_id: str,
        clips: list[dict[str, Any]],
        stars: int,
        comment: str,
        *,
        include_rated: bool = False,
    ) -> list[str]:
        stamp = now()
        rated: list[str] = []
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            for clip in clips:
                values = (
                    job_id,
                    clip["clip_id"],
                    stars,
                    comment,
                    json.dumps(clip["context"], ensure_ascii=False),
                    stamp,
                )
                if include_rated:
                    cursor = db.execute(
                        "INSERT INTO feedback VALUES(?,?,?,?,?,?) "
                        "ON CONFLICT(job_id,clip_id) DO UPDATE SET stars=excluded.stars, "
                        "comment=excluded.comment,context=excluded.context,"
                        "updated_at=excluded.updated_at",
                        values,
                    )
                else:
                    cursor = db.execute(
                        "INSERT OR IGNORE INTO feedback VALUES(?,?,?,?,?,?)", values
                    )
                if cursor.rowcount:
                    rated.append(str(clip["clip_id"]))
        return rated

    def ratings(self, job_id: str) -> dict[str, dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute(
                "SELECT clip_id,stars,comment,updated_at FROM feedback WHERE job_id=?", (job_id,)
            ).fetchall()
        return {str(row["clip_id"]): dict(row) for row in rows}

    def examples(self) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = []
            for lo, hi, limit in [(4, 5, 4), (1, 2, 4), (3, 3, 2)]:
                rows.extend(
                    db.execute(
                        "SELECT stars,comment,context FROM feedback WHERE stars BETWEEN ? AND ? "
                        "ORDER BY updated_at DESC LIMIT ?",
                        (lo, hi, limit),
                    ).fetchall()
                )
        return [
            {**json.loads(r["context"]), "stars": r["stars"], "comment": r["comment"]} for r in rows
        ]

    def stats(self) -> dict[str, Any]:
        with self.connection() as db:
            row = db.execute(
                "SELECT COUNT(*) AS rated_clips,ROUND(AVG(stars),1) AS average_stars,"
                "COALESCE(SUM(stars>=4),0) AS positive FROM feedback"
            ).fetchone()
        assert row is not None
        return dict(row)
