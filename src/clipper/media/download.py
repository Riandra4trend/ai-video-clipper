"""Video URLs -> local MP4 in the workspace, via yt-dlp (YouTube and the many other sites it
supports).

Files are cached in ``<workspace>/downloads`` under the site's video id, so running the same URL
again reuses the download. The page's title, channel and description become source metadata,
which the semantic layer passes to the reasoner as context. YouTube additionally needs a
JavaScript runtime (Deno or Node.js) to solve its playback challenges; ``download.js_runtime:
auto`` picks the first one on PATH.
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clipper.config import AppConfig
from clipper.errors import ClipperError
from clipper.media.ffmpeg import find_tools
from clipper.media.replay import clean_heatmap

log = logging.getLogger(__name__)

DOWNLOADS_DIR = "downloads"
DESCRIPTION_CHARS = 1000
# yt-dlp runtime name -> executable, in yt-dlp's order of preference.
JS_RUNTIMES = {"deno": "deno", "node": "node", "quickjs": "qjs", "bun": "bun"}
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def is_url(text: str) -> bool:
    return bool(_URL_RE.match(text.strip()))


@dataclass(frozen=True)
class Download:
    path: Path
    metadata: dict[str, Any]


def js_runtimes(spec: str) -> dict[str, dict[str, str]] | None:
    """yt-dlp ``js_runtimes`` for ``download.js_runtime``: ``auto`` = first runtime on PATH,
    otherwise ``name`` or ``name:path``. None leaves yt-dlp's default (Deno only)."""
    if spec != "auto":
        name, _, path = spec.partition(":")
        return {name: {"path": path} if path else {}}
    for name, exe in JS_RUNTIMES.items():
        if found := shutil.which(exe):
            return {name: {"path": found}}
    return None


def download_video(
    url: str,
    cfg: AppConfig,
    *,
    end_s: float | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> Download:
    """Download (or reuse) the single video behind ``url``."""
    import yt_dlp  # only needed for URL inputs

    out_dir = cfg.workspace_dir / DOWNLOADS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = _Progress()
    opts: dict[str, Any] = {
        "format": cfg.download.format,
        # Best stream up to max_resolution, H.264 + AAC first: they merge into MP4 without
        # re-encoding and decode fastest in every later stage.
        "format_sort": [f"res:{cfg.download.max_resolution}", "+codec:avc:m4a"],
        "merge_output_format": "mp4",
        "outtmpl": str(
            out_dir
            / ("%(title).80B [%(id)s]" + (f"-first-{end_s:g}s" if end_s else "") + ".%(ext)s")
        ),
        "noplaylist": True,
        "overwrites": False,
        "ffmpeg_location": find_tools(cfg.tools).ffmpeg,
        "js_runtimes": js_runtimes(cfg.download.js_runtime),
        "logger": _Logger(),
        "progress_hooks": [progress, *([on_progress] if on_progress else [])],
        "noprogress": True,
        "retries": 10,
        "fragment_retries": 10,
    }
    if end_s is not None:
        opts["download_ranges"] = yt_dlp.utils.download_range_func(None, [(0, end_s)])
    log.info("download: resolving %s", url)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False, process=False)
            if not info or info.get("_type", "video") in {"playlist", "multi_video"}:
                raise ClipperError(f"{url} is a playlist; pass the URLs of single videos")
            info = ydl.process_ie_result(info, download=True)
    except yt_dlp.utils.DownloadError as exc:
        raise ClipperError(f"cannot download {url}: {exc}") from exc
    downloads = info.get("requested_downloads") or []
    if not downloads:
        raise ClipperError(f"{url}: yt-dlp returned no downloadable video")
    path = Path(downloads[0]["filepath"])
    if not progress.downloaded:
        log.info("download: reusing %s", path.name)
    return Download(path, video_metadata(info))


def video_metadata(info: dict[str, Any]) -> dict[str, Any]:
    """Page metadata the reasoner sees (title, channel, description) plus provenance."""
    description = (info.get("description") or "").strip()
    if len(description) > DESCRIPTION_CHARS:
        description = description[:DESCRIPTION_CHARS].rstrip() + "…"
    meta = {
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "description": description,
        "url": info.get("webpage_url") or info.get("original_url"),
        "site": info.get("extractor_key"),
        "video_id": info.get("id"),
        "upload_date": info.get("upload_date"),
        "replay_heatmap": clean_heatmap(info.get("heatmap")),
    }
    return {key: value for key, value in meta.items() if value}


class _Logger:
    """yt-dlp chatter at debug level, warnings as warnings. Errors are raised as DownloadError
    (and reported once, by the caller)."""

    def debug(self, msg: str) -> None:
        log.debug("yt-dlp: %s", msg.removeprefix("[debug] "))

    def warning(self, msg: str) -> None:
        log.warning("yt-dlp: %s", msg)

    def error(self, msg: str) -> None:
        log.debug("yt-dlp: %s", msg)


class _Progress:
    """One log line per quarter of each downloaded stream (video, then audio)."""

    def __init__(self) -> None:
        self.downloaded = False
        self._quarters: dict[str, int] = {}

    def __call__(self, status: dict[str, Any]) -> None:
        name = Path(str(status.get("filename", ""))).name
        if status.get("status") == "downloading":
            self.downloaded = True
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            if not total:
                return
            quarter = int(4 * (status.get("downloaded_bytes") or 0) / total)
            if 0 < quarter < 4 and quarter > self._quarters.get(name, 0):
                self._quarters[name] = quarter
                speed = (status.get("speed") or 0) / 1e6
                log.info(
                    "download: %s %d%% of %.0f MB (%.1f MB/s)",
                    name,
                    25 * quarter,
                    total / 1e6,
                    speed,
                )
        elif status.get("status") == "finished" and self.downloaded:
            log.info("download: %s finished", name)
