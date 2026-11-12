"""URL inputs go through the real yt-dlp path against a local web server (no internet)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from clipper.app import new_session
from clipper.config import AppConfig
from clipper.errors import ClipperError
from clipper.media.ffmpeg import Tools
from conftest import make_video

pytestmark = pytest.mark.media


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def site(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """(base URL, served directory) of a throwaway local web server."""
    root = tmp_path / "site"
    root.mkdir()
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", root
    finally:
        server.shutdown()
        server.server_close()


def test_url_is_downloaded_once_and_page_metadata_fills_the_gaps(
    tools: Tools, cfg: AppConfig, site: tuple[str, Path]
) -> None:
    base, root = site
    make_video(tools, root / "talk.mp4", audio=None, duration=2.0)
    url = f"{base}/talk.mp4"

    first = new_session(url, cfg, user_metadata={"title": "Ep. 12"}, with_job=False)
    first.close()
    downloaded = Path(first.source.path)
    assert downloaded.parent == cfg.workspace_dir / "downloads"
    assert first.source.duration == pytest.approx(2.0, abs=0.1)
    assert first.source.user_metadata["url"] == url  # provenance from the page
    assert first.source.user_metadata["title"] == "Ep. 12"  # what the user set wins
    written = downloaded.stat().st_mtime_ns

    second = new_session(url, cfg, with_job=False)
    second.close()
    assert second.source.source_id == first.source.source_id
    assert downloaded.stat().st_mtime_ns == written  # reused, not fetched again
    assert list(downloaded.parent.glob("*.mp4")) == [downloaded]


def test_unreachable_url_fails_with_a_clean_error(cfg: AppConfig, site: tuple[str, Path]) -> None:
    base, _ = site
    with pytest.raises(ClipperError, match="cannot download"):
        new_session(f"{base}/missing.mp4", cfg, with_job=False)
