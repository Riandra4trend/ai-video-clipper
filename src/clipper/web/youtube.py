"""Local YouTube automation with durable slots and resumable uploads."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from clipper.web.models import RunRequest

log = logging.getLogger(__name__)
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]
SOURCES = [
    ("Rockaroma ID", "UCrI6c17u5Fvrf2mFDOAhRFQ", r"kasih paham bro"),
    ("Grind Boys", "UCxLyVB3oV_aOLIouyfW7HUQ", r"grind\s*boys\s*eps"),
    ("Authenticity ID", "UCCRi6YZ63-6HT7L8nD3Lvhw", r"podcast.*(naik clas|soleh)|naik clas"),
    ("ABG Siniar", "UCicAVmJxZ3u2vAJkHrh0ZTw", r"^abg\s*[-–]"),
]
WIB = ZoneInfo("Asia/Jakarta")
UPLOAD_LIMIT = 10


def next_slot(after: datetime, occupied: set[str]) -> str:
    local = after.astimezone(WIB)
    for day in range(3660):
        date = local.date() + timedelta(days=day)
        for hour in (12, 16, 19):
            slot = datetime(date.year, date.month, date.day, hour, tzinfo=WIB).astimezone(UTC)
            value = slot.isoformat()
            if slot > after and value not in occupied:
                return value
    raise ValueError("Antrean jadwal penuh.")


def seconds(duration: str) -> int:
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", duration)
    return (
        sum(int(v or 0) * n for v, n in zip(match.groups(), (3600, 60, 1), strict=True))
        if match
        else 0
    )


class YouTube:
    def __init__(self, studio: Any) -> None:
        self.studio = studio
        self.store = studio.store
        self.root = studio.cfg.workspace_dir / "youtube"
        self.root.mkdir(parents=True, exist_ok=True)
        self.client_file = self.root / "client.json"
        self.token_file = self.root / "token.json"
        self.flow: Any = None
        self.oauth_state: str | None = None
        self.auth_lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.scan_at = datetime.min.replace(tzinfo=UTC)
        with self.store.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS youtube_settings (
                    id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER NOT NULL DEFAULT 0,
                    channel_id TEXT, channel_title TEXT, error TEXT);
                INSERT OR IGNORE INTO youtube_settings(id) VALUES(1);
                CREATE TABLE IF NOT EXISTS youtube_sources (
                    video_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS youtube_uploads (
                    job_id TEXT NOT NULL, clip_id TEXT NOT NULL, run_id TEXT NOT NULL,
                    title TEXT NOT NULL, publish_at TEXT NOT NULL UNIQUE,
                    state TEXT NOT NULL DEFAULT 'queued', video_id TEXT, session_uri TEXT,
                    error TEXT, PRIMARY KEY(job_id,clip_id));
            """)
            for table, column in (
                ("youtube_settings", "upload_pause_until"),
                ("youtube_uploads", "started_at"),
            ):
                columns = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
                if column not in columns:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
            # Old rows have no upload timestamp: conservatively count them for the next 24h.
            db.execute(
                "UPDATE youtube_uploads SET started_at=? WHERE started_at IS NULL "
                "AND (video_id IS NOT NULL OR state='uploading')",
                (datetime.now(UTC).isoformat(),),
            )
            db.execute(
                "UPDATE youtube_uploads SET state='attention',error=? WHERE "
                "state='uploading' AND session_uri IS NULL",
                ("Upload terputus sebelum sesi tersimpan. Periksa channel sebelum mencoba lagi.",),
            )
            db.execute(
                "UPDATE youtube_uploads SET state='queued' "
                "WHERE state='uploading' AND session_uri IS NOT NULL"
            )

    @staticmethod
    def save_private(path: Path, value: str) -> None:
        temporary = path.with_suffix(".tmp")
        temporary.touch(mode=0o600, exist_ok=True)
        temporary.chmod(0o600)
        temporary.write_text(value, encoding="utf-8")
        temporary.replace(path)
        path.chmod(0o600)

    def install_client(self, path: Path) -> None:
        data = json.loads(path.read_text())
        if "installed" not in data:
            raise ValueError("Gunakan OAuth client bertipe Desktop app.")
        self.save_private(self.client_file, json.dumps(data))

    def begin(self, callback: str) -> str:
        if not self.client_file.exists():
            raise ValueError("File OAuth client belum dikonfigurasi.")
        with self.auth_lock:
            self.flow = Flow.from_client_secrets_file(
                str(self.client_file), scopes=SCOPES, autogenerate_code_verifier=True
            )
            self.flow.redirect_uri = callback
            url, self.oauth_state = self.flow.authorization_url(
                access_type="offline", prompt="consent", include_granted_scopes="true"
            )
            return str(url)

    def finish(self, code: str, state: str) -> None:
        with self.auth_lock:
            flow = self.flow
            if flow is None or state != self.oauth_state:
                raise ValueError("Sesi login tidak cocok. Mulai Hubungkan YouTube lagi.")
            flow.fetch_token(code=code)
            creds = flow.credentials
            api = build("youtube", "v3", credentials=creds, cache_discovery=False)
            channels = api.channels().list(part="id,snippet", mine=True).execute()["items"]
            target = api.channels().list(part="id", forHandle="dapetmomen").execute()["items"]
            if not channels or not target or channels[0]["id"] != target[0]["id"]:
                self.flow = None
                raise ValueError("Pilih channel @dapetmomen saat login Google.")
            self.save_private(self.token_file, creds.to_json())
            self.flow = None
            with self.store.connection() as db:
                db.execute(
                    "UPDATE youtube_settings SET enabled=0,channel_id=?,channel_title=?,error=NULL "
                    "WHERE id=1",
                    (channels[0]["id"], channels[0]["snippet"]["title"]),
                )

    def api(self) -> Any:
        creds = Credentials.from_authorized_user_file(  # type: ignore[no-untyped-call]
            str(self.token_file), SCOPES
        )
        if not creds.valid:
            creds.refresh(Request())
            self.save_private(self.token_file, creds.to_json())
        return build("youtube", "v3", credentials=creds, cache_discovery=False)

    def status(self) -> dict[str, Any]:
        with self.store.connection() as db:
            settings = dict(db.execute("SELECT * FROM youtube_settings WHERE id=1").fetchone())
            uploads = [
                dict(r)
                for r in db.execute(
                    "SELECT run_id,clip_id,title,publish_at,state,video_id,error "
                    "FROM youtube_uploads ORDER BY publish_at"
                )
            ]
        return {
            **settings,
            "configured": self.client_file.exists(),
            "connected": self.token_file.exists(),
            "slots": ["12:00", "16:00", "19:00"],
            "timezone": "Asia/Jakarta",
            "sources": [s[0] for s in SOURCES],
            "uploads": uploads,
            "upload_limit_24h": UPLOAD_LIMIT,
        }

    def enable(self, enabled: bool) -> None:
        if enabled and not self.token_file.exists():
            raise ValueError("Hubungkan channel YouTube terlebih dahulu.")
        with self.store.connection() as db:
            db.execute("UPDATE youtube_settings SET enabled=?,error=NULL WHERE id=1", (enabled,))

    def start(self) -> None:
        self.thread = threading.Thread(target=self.work, name="youtube-autopilot", daemon=True)
        self.thread.start()

    def work(self) -> None:
        while not self.studio.stop_event.is_set():
            try:
                if self.status()["enabled"]:
                    api = self.api()
                    self.collect()
                    self.upload_one(api)
                    if datetime.now(UTC) >= self.scan_at:
                        self.scan_at = datetime.now(UTC) + timedelta(hours=6)
                        self.discover(api)
            except Exception:
                log.exception("YouTube autopilot failed")
                with self.store.connection() as db:
                    db.execute(
                        "UPDATE youtube_settings SET error=? WHERE id=1",
                        (
                            "Otomatisasi tertunda. Cek login YouTube dan log server; akan dicoba "
                            "kembali.",
                        ),
                    )
            self.studio.stop_event.wait(30)

    def discover(self, api: Any) -> None:
        runs = self.store.list_runs()
        if any(r["state"] in {"queued", "running"} for r in runs):
            return
        with self.store.connection() as db:
            pending = db.execute(
                "SELECT COUNT(*) FROM youtube_uploads WHERE state IN "
                "('queued','scheduled') AND publish_at>?",
                (datetime.now(UTC).isoformat(),),
            ).fetchone()[0]
            known = {r[0] for r in db.execute("SELECT video_id FROM youtube_sources")}
        if pending >= 9:
            return
        known.update(r["request"]["url"].split("v=")[-1] for r in runs)
        candidates = []
        for _name, channel, pattern in SOURCES:
            info = api.channels().list(part="contentDetails", id=channel).execute()["items"]
            if not info:
                continue
            playlist = info[0]["contentDetails"]["relatedPlaylists"]["uploads"]
            entries = (
                api.playlistItems()
                .list(part="snippet,contentDetails", playlistId=playlist, maxResults=30)
                .execute()["items"]
            )
            for item in entries:
                vid = item["contentDetails"]["videoId"]
                snippet = item["snippet"]
                if vid not in known and re.search(pattern, snippet["title"], re.I):
                    candidates.append((snippet["publishedAt"], vid))
        for _, vid in sorted(candidates, reverse=True):
            details = (
                api.videos().list(part="contentDetails,status,snippet", id=vid).execute()["items"]
            )
            if not details:
                continue
            video = details[0]
            if (
                not 1200 <= seconds(video["contentDetails"]["duration"]) <= 14400
                or video["snippet"].get("liveBroadcastContent") != "none"
            ):
                continue
            request = RunRequest(url=f"https://www.youtube.com/watch?v={vid}")
            # Queue insertion and source reservation share a transaction to survive restarts.
            run_id = uuid.uuid4().hex
            stamp = datetime.now(UTC).isoformat()
            with self.store.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM youtube_sources WHERE video_id=?", (vid,)).fetchone():
                    continue
                db.execute(
                    "INSERT INTO runs(id,request,title,created_at,updated_at) VALUES(?,?,?,?,?)",
                    (run_id, request.model_dump_json(), video["snippet"]["title"], stamp, stamp),
                )
                db.execute("INSERT INTO youtube_sources VALUES(?,?,?)", (vid, run_id, stamp))
            self.studio.wake.set()
            return

    def collect(self) -> None:
        with self.store.connection() as db:
            ids = [r[0] for r in db.execute("SELECT run_id FROM youtube_sources")]
        for run_id in ids:
            run = self.studio.detail(run_id)
            # Final rendered clips are safe to collect even when other candidates hit a budget.
            if run["state"] not in {"done", "partial"}:
                continue
            with self.store.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                occupied = {r[0] for r in db.execute("SELECT publish_at FROM youtube_uploads")}
                for clip in run["clips"]:
                    if not any(
                        r["aspect"] == "9:16" and r["qa_passed"] is True for r in clip["renders"]
                    ):
                        continue
                    if db.execute(
                        "SELECT 1 FROM youtube_uploads WHERE job_id=? AND clip_id=?",
                        (run["job_id"], clip["clip_id"]),
                    ).fetchone():
                        continue
                    slot = next_slot(datetime.now(UTC) + timedelta(hours=2), occupied)
                    occupied.add(slot)
                    db.execute(
                        "INSERT INTO youtube_uploads(job_id,clip_id,run_id,title,publish_at) "
                        "VALUES(?,?,?,?,?)",
                        (run["job_id"], clip["clip_id"], run_id, clip["title"], slot),
                    )

    def upload_one(self, api: Any) -> None:
        with self.store.connection() as db:
            row = db.execute(
                "SELECT * FROM youtube_uploads WHERE state='queued' ORDER BY publish_at LIMIT 1"
            ).fetchone()
        if row is None:
            return
        row = dict(row)
        key = (row["job_id"], row["clip_id"])
        if row["session_uri"] and datetime.fromisoformat(row["publish_at"]) <= datetime.now(UTC):
            with self.store.connection() as db:
                db.execute(
                    "UPDATE youtube_uploads SET state='attention',error=? "
                    "WHERE job_id=? AND clip_id=?",
                    ("Jadwal sesi upload sudah lewat. Periksa di YouTube Studio.", *key),
                )
            return
        if not row["session_uri"] and datetime.fromisoformat(row["publish_at"]) <= datetime.now(
            UTC
        ) + timedelta(hours=1):
            with self.store.connection() as db:
                occupied = {r[0] for r in db.execute("SELECT publish_at FROM youtube_uploads")}
                row["publish_at"] = next_slot(datetime.now(UTC) + timedelta(hours=2), occupied)
                db.execute(
                    "UPDATE youtube_uploads SET publish_at=? WHERE job_id=? AND clip_id=?",
                    (row["publish_at"], *key),
                )
        path, clip = self.studio.media(row["run_id"], row["clip_id"], "9x16")
        run = self.studio.detail(row["run_id"])
        description = (
            f"{clip['title']}\n\n{clip['description']}\n\n"
            f"Tonton video lengkapnya:\n{run['request']['url']}\n\n#shorts"
        )
        if not self.reserve_upload(row):
            return
        request = api.videos().insert(
            part="snippet,status",
            body={
                "snippet": {
                    "title": clip["title"][:100],
                    "description": description[:5000],
                    "categoryId": "24",
                },
                "status": {
                    "privacyStatus": "private",
                    "publishAt": row["publish_at"],
                    "selfDeclaredMadeForKids": False,
                },
            },
            media_body=MediaFileUpload(str(path), chunksize=8 * 1024 * 1024, resumable=True),
        )
        request.resumable_uri = row["session_uri"]
        if row["session_uri"]:
            request._in_error_state = True
        with self.store.connection() as db:
            db.execute(
                "UPDATE youtube_uploads SET state='uploading' WHERE job_id=? AND clip_id=?", key
            )
        try:
            response = None
            while response is None and not self.studio.stop_event.is_set():
                _, response = request.next_chunk(num_retries=3)
                with self.store.connection() as db:
                    db.execute(
                        "UPDATE youtube_uploads SET session_uri=? WHERE job_id=? AND clip_id=?",
                        (request.resumable_uri, *key),
                    )
            with self.store.connection() as db:
                if response:
                    db.execute(
                        "UPDATE youtube_uploads SET state='scheduled',video_id=?,error=NULL "
                        "WHERE job_id=? AND clip_id=?",
                        (response["id"], *key),
                    )
                else:
                    db.execute(
                        "UPDATE youtube_uploads SET state='queued' WHERE job_id=? AND clip_id=?",
                        key,
                    )
        except HttpError as exc:
            if self.defer_rejected_upload(exc, row, request.resumable_uri):
                return
            self.hold_upload(key, request.resumable_uri)
            raise
        except Exception:
            self.hold_upload(key, request.resumable_uri)
            raise

    def hold_upload(self, key: tuple[str, str], session_uri: str | None) -> None:
        # An ambiguous response may already have created a video; never start a duplicate.
        with self.store.connection() as db:
            db.execute(
                "UPDATE youtube_uploads SET state='attention',session_uri=?,error=? "
                "WHERE job_id=? AND clip_id=?",
                (
                    session_uri,
                    "Upload perlu diperiksa di YouTube Studio sebelum diulang.",
                    *key,
                ),
            )

    def reserve_upload(self, row: dict[str, Any]) -> bool:
        """Reserve before network IO; count ambiguous requests against the rolling limit."""
        now = datetime.now(UTC)
        cutoff = (now - timedelta(hours=24)).isoformat()
        with self.store.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            settings = db.execute(
                "SELECT upload_pause_until FROM youtube_settings WHERE id=1"
            ).fetchone()
            if settings[0] and datetime.fromisoformat(settings[0]) > now:
                return False
            key = (row["job_id"], row["clip_id"])
            current = db.execute(
                "SELECT state FROM youtube_uploads WHERE job_id=? AND clip_id=?", key
            ).fetchone()
            if current is None or current[0] != "queued":
                return False
            recent = db.execute(
                "SELECT started_at FROM youtube_uploads WHERE started_at>? ORDER BY started_at",
                (cutoff,),
            ).fetchall()
            if not row["session_uri"] and len(recent) >= UPLOAD_LIMIT:
                until = datetime.fromisoformat(recent[0][0]) + timedelta(hours=24)
                db.execute(
                    "UPDATE youtube_settings SET upload_pause_until=?,error=? WHERE id=1",
                    (
                        until.isoformat(),
                        "Batas 10 upload per 24 jam tercapai. Antrean dilanjutkan otomatis.",
                    ),
                )
                return False
            db.execute(
                "UPDATE youtube_uploads SET state='uploading',started_at=COALESCE(started_at,?) "
                "WHERE job_id=? AND clip_id=?",
                (now.isoformat(), *key),
            )
            db.execute("UPDATE youtube_settings SET upload_pause_until=NULL,error=NULL WHERE id=1")
        return True

    def defer_rejected_upload(
        self, exc: HttpError, row: dict[str, Any], session_uri: str | None
    ) -> bool:
        # A rejected session creation is definite; an interrupted media transfer is ambiguous.
        if session_uri:
            return False
        try:
            errors = json.loads(exc.content).get("error", {}).get("errors", [])
            reasons = {item.get("reason") for item in errors}
        except (ValueError, TypeError, AttributeError):
            return False
        limited = bool(reasons & {"uploadLimitExceeded", "quotaExceeded", "dailyLimitExceeded"})
        throttled = (
            bool(reasons & {"rateLimitExceeded", "userRateLimitExceeded"}) or exc.resp.status == 429
        )
        if not limited and not throttled:
            return False
        until = datetime.now(UTC) + (timedelta(hours=24) if limited else timedelta(hours=1))
        message = "YouTube membatasi upload. Antrean dijeda dan akan dicoba kembali otomatis."
        with self.store.connection() as db:
            db.execute(
                "UPDATE youtube_uploads SET state='queued',started_at=NULL,error=? "
                "WHERE job_id=? AND clip_id=?",
                (message, row["job_id"], row["clip_id"]),
            )
            db.execute(
                "UPDATE youtube_settings SET upload_pause_until=?,error=? WHERE id=1",
                (until.isoformat(), message),
            )
        return True
