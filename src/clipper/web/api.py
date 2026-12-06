"""Loopback-only HTTP API and static UI. Run with ``python -m clipper serve``."""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zipfile import ZIP_STORED, ZipFile

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

from clipper.config import AppConfig, load_config
from clipper.web.models import BulkFeedbackRequest, FeedbackRequest, RunRequest
from clipper.web.service import Studio

STATIC_DIR = Path(__file__).parent / "static"


class AutopilotRequest(BaseModel):
    enabled: bool


def create_app(cfg: AppConfig | None = None, *, run_worker: bool = True) -> FastAPI:
    studio = Studio(cfg or load_config())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        studio.start(worker=run_worker)
        yield
        studio.stop()

    app = FastAPI(
        title="AI Video Clipper Studio",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.state.studio = studio
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )

    @app.middleware("http")
    async def local_security(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin:
                parsed = urlsplit(origin)
                expected = f"{request.url.scheme}://{request.url.netloc}"
                if f"{parsed.scheme}://{parsed.netloc}" != expected:
                    return JSONResponse({"detail": "Permintaan harus berasal dari UI lokal."}, 403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; media-src 'self'; connect-src 'self'; "
            "font-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(KeyError)
    async def missing(request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse({"detail": "Video atau klip tidak ditemukan."}, status_code=404)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        message = (
            str(errors[0]["msg"]).removeprefix("Value error, ") if errors else "Input tidak valid."
        )
        return JSONResponse({"detail": message}, status_code=422)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/youtube")
    def youtube_status() -> dict[str, Any]:
        return studio.youtube.status()

    @app.post("/api/youtube/connect")
    def youtube_connect(request: Request) -> dict[str, str]:
        try:
            callback = str(request.base_url).rstrip("/") + "/api/youtube/callback"
            return {"url": studio.youtube.begin(callback)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/youtube/callback", include_in_schema=False)
    def youtube_callback(code: str = "", state: str = "", error: str = "") -> HTMLResponse:
        if error or not code:
            return HTMLResponse("Login dibatalkan. Kembali ke Clipper Studio.", status_code=400)
        try:
            studio.youtube.finish(code, state)
        except Exception:
            return HTMLResponse(
                "Login belum tersambung. Pastikan memilih @dapetmomen, lalu ulangi dari studio.",
                status_code=400,
            )
        return HTMLResponse(
            '<p>Channel @dapetmomen tersambung.</p><a href="/">Kembali ke studio</a>'
        )

    @app.put("/api/youtube/autopilot")
    def youtube_enable(body: AutopilotRequest) -> dict[str, Any]:
        try:
            studio.youtube.enable(body.enabled)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return studio.youtube.status()

    @app.get("/api/runs")
    def runs() -> dict[str, Any]:
        return {"runs": studio.store.list_runs(), "feedback": studio.store.stats()}

    @app.post("/api/runs", status_code=202)
    def submit(body: RunRequest) -> dict[str, Any]:
        return studio.submit(body)

    @app.get("/api/runs/{run_id}")
    def detail(run_id: str) -> dict[str, Any]:
        return studio.detail(run_id)

    @app.post("/api/runs/{run_id}/resume", status_code=202)
    def resume(run_id: str) -> dict[str, Any]:
        studio.store.get(run_id)
        if not studio.store.retry(run_id):
            raise HTTPException(409, "Video ini sedang diproses atau sudah selesai.")
        studio.wake.set()
        return studio.store.get(run_id)

    @app.put("/api/runs/{run_id}/clips/{clip_id}/feedback")
    def rate(run_id: str, clip_id: str, body: FeedbackRequest) -> dict[str, Any]:
        run = studio.detail(run_id)
        clip = next((c for c in run["clips"] if c["clip_id"] == clip_id), None)
        if clip is None:
            raise HTTPException(404, "Klip belum tersedia untuk diberi feedback.")
        context = {
            "title": clip["title"],
            "video_title": run["title"],
            "transcript": clip["transcript"][:1600],
            "reasons": clip["reasons"][:4],
            "decision_source": clip["decision_source"],
        }
        return studio.store.rate(run["job_id"], clip_id, body.stars, body.comment, context)

    @app.post("/api/runs/{run_id}/feedback/bulk")
    def rate_unrated(run_id: str, body: BulkFeedbackRequest) -> dict[str, Any]:
        run = studio.detail(run_id)
        existing_ids = {clip["clip_id"] for clip in run["clips"] if clip["feedback"]}
        clips = [
            {
                "clip_id": clip["clip_id"],
                "context": {
                    "title": clip["title"],
                    "video_title": run["title"],
                    "transcript": clip["transcript"][:1600],
                    "reasons": clip["reasons"][:4],
                    "decision_source": clip["decision_source"],
                },
            }
            for clip in run["clips"]
            if body.include_rated or not clip["feedback"]
        ]
        rated_ids = studio.store.rate_unrated(
            str(run["job_id"]), clips, body.stars, body.comment, include_rated=body.include_rated
        )
        return {
            "rated_clip_ids": rated_ids,
            "rated_count": len(rated_ids),
            "skipped_count": len(run["clips"]) - len(rated_ids),
            "replaced_count": len(existing_ids.intersection(rated_ids)),
        }

    @app.get("/api/runs/{run_id}/download-all")
    def download_all(run_id: str, aspect: str = "9x16") -> FileResponse:
        if aspect not in {"9x16", "16x9"}:
            raise HTTPException(422, "Pilih format 9x16 atau 16x9.")
        run = studio.detail(run_id)
        clips = [
            (
                clip,
                next(
                    (
                        item
                        for item in clip["renders"]
                        if item["aspect"].replace(":", "x") == aspect
                    ),
                    None,
                ),
            )
            for clip in run["clips"]
        ]
        clips = [(clip, render) for clip, render in clips if render is not None]
        if not clips:
            raise HTTPException(404, "Belum ada klip siap diunduh dalam format ini.")

        def safe_name(value: str, fallback: str) -> str:
            name = re.sub(r"[^\w .-]", "", value, flags=re.UNICODE).strip(" .-")
            return re.sub(r"\s+", " ", name)[:120] or fallback

        archive_title = safe_name(run["title"], "video")
        with tempfile.NamedTemporaryFile(
            prefix="clipper-", suffix=".zip", delete=False
        ) as temporary:
            archive_path = Path(temporary.name)
        try:
            with ZipFile(archive_path, "w", compression=ZIP_STORED) as archive:
                for index, (clip, _) in enumerate(clips, start=1):
                    path, _ = studio.media(run_id, clip["clip_id"], aspect)
                    clip_title = safe_name(clip["title"], clip["clip_id"])
                    archive.write(
                        path,
                        arcname=f"{index:02d} - {clip_title} - {aspect}.mp4",
                    )
        except Exception:
            archive_path.unlink(missing_ok=True)
            raise
        return FileResponse(
            archive_path,
            media_type="application/zip",
            filename=f"{archive_title}.zip",
            background=BackgroundTask(archive_path.unlink, missing_ok=True),
        )

    @app.get("/api/runs/{run_id}/clips/{clip_id}/{aspect}/video")
    def video(run_id: str, clip_id: str, aspect: str, download: bool = False) -> FileResponse:
        path, clip = studio.media(run_id, clip_id, aspect)
        name = re.sub(r"[^\w .-]", "", clip["title"]).strip()[:80] or clip_id
        return FileResponse(
            path,
            media_type="video/mp4",
            filename=f"{name}-{aspect}.mp4" if download else None,
            content_disposition_type="attachment" if download else "inline",
        )

    @app.get("/api/runs/{run_id}/clips/{clip_id}/{aspect}/poster")
    def poster(run_id: str, clip_id: str, aspect: str) -> FileResponse:
        path, _ = studio.media(run_id, clip_id, aspect)
        return FileResponse(studio.poster(path), media_type="image/jpeg")

    @app.get("/", include_in_schema=False)
    def index() -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        for name in ("styles.css", "app.js"):
            version = hashlib.sha256((STATIC_DIR / name).read_bytes()).hexdigest()[:12]
            html = re.sub(
                rf"/static/{re.escape(name)}(?:\?v=[a-f0-9]+)?",
                f"/static/{name}?v={version}",
                html,
            )
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")
    return app
