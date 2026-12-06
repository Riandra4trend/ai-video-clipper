import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipper.web.store import Store
from clipper.web.youtube import YouTube, next_slot, seconds


def automation(tmp_path: Path) -> YouTube:
    studio = SimpleNamespace(
        cfg=SimpleNamespace(workspace_dir=tmp_path),
        store=Store(tmp_path / "studio.sqlite3"),
        stop_event=threading.Event(),
    )
    return YouTube(studio)


def test_three_slots_use_wib_skip_occupied_and_roll_to_next_day() -> None:
    now = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    first = next_slot(now, set())
    assert first == "2026-12-02T05:00:00+00:00"
    second = next_slot(now, {first})
    assert second == "2026-12-02T09:00:00+00:00"
    third = next_slot(now, {first, second})
    assert third == "2026-12-02T12:00:00+00:00"
    assert next_slot(now, {first, second, third}) == "2026-12-03T05:00:00+00:00"
    assert seconds("PT1H16M41S") == 4601


@pytest.mark.parametrize("state", ["done", "partial"])
def test_collect_is_durable_deduplicated_and_only_passed_vertical(
    tmp_path: Path, state: str
) -> None:
    youtube = automation(tmp_path)
    with youtube.store.connection() as db:
        db.execute("INSERT INTO youtube_sources VALUES(?,?,?)", ("video", "run", "now"))
    youtube.studio.detail = lambda _: {
        "state": state,
        "job_id": "job",
        "clips": [
            {
                "clip_id": "good",
                "title": "Good",
                "renders": [{"aspect": "9:16", "qa_passed": True}],
            },
            {"clip_id": "bad", "title": "Bad", "renders": [{"aspect": "9:16", "qa_passed": False}]},
        ],
    }
    youtube.collect()
    youtube.collect()
    rows = youtube.status()["uploads"]
    assert len(rows) == 1 and rows[0]["clip_id"] == "good"
    assert rows[0]["state"] == "queued"
    restarted = YouTube(youtube.studio)
    assert restarted.status()["uploads"] == rows


def test_restart_holds_ambiguous_uploads_and_retains_resumable_session(tmp_path: Path) -> None:
    youtube = automation(tmp_path)
    with youtube.store.connection() as db:
        for index, uri in enumerate([None, "https://upload.example/session"]):
            db.execute(
                "INSERT INTO youtube_uploads(job_id,clip_id,run_id,title,publish_at,"
                "state,session_uri) "
                "VALUES(?,?,?,?,?,?,?)",
                ("job", str(index), "run", "Title", f"2026-12-0{index + 3}", "uploading", uri),
            )
    restarted = YouTube(youtube.studio)
    assert [row["state"] for row in restarted.status()["uploads"]] == ["attention", "queued"]


def test_oauth_state_mismatch_cannot_save_token(tmp_path: Path) -> None:
    youtube = automation(tmp_path)
    youtube.flow = object()
    youtube.oauth_state = "expected"
    with pytest.raises(ValueError, match="Sesi login"):
        youtube.finish("code", "wrong")
    assert not youtube.token_file.exists()


def test_upload_schedules_private_video_once_and_holds_ambiguous_failure(tmp_path: Path) -> None:
    youtube = automation(tmp_path)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"fake media")
    youtube.studio.media = lambda *_: (
        media,
        {"title": "Title", "description": "A complete moment"},
    )
    youtube.studio.detail = lambda _: {"request": {"url": "https://youtu.be/OP0GxkvAKtE"}}
    slot = next_slot(datetime.now(UTC), set())
    with youtube.store.connection() as db:
        db.execute(
            "INSERT INTO youtube_uploads(job_id,clip_id,run_id,title,publish_at) VALUES(?,?,?,?,?)",
            ("job", "clip", "run", "Title", slot),
        )
    calls = []

    class Upload:
        resumable_uri = "https://upload.example/session"

        def next_chunk(self, num_retries=0):
            return None, {"id": "uploaded-video"}

    def insert(**kwargs):
        calls.append(kwargs)
        return Upload()

    api = SimpleNamespace(videos=lambda: SimpleNamespace(insert=insert))
    youtube.upload_one(api)
    youtube.upload_one(api)
    assert len(calls) == 1
    assert calls[0]["body"]["status"]["privacyStatus"] == "private"
    assert calls[0]["body"]["status"]["publishAt"]
    assert "https://youtu.be/OP0GxkvAKtE" in calls[0]["body"]["snippet"]["description"]
    assert youtube.status()["uploads"][0]["video_id"] == "uploaded-video"

    with youtube.store.connection() as db:
        db.execute("UPDATE youtube_uploads SET state='queued',video_id=NULL")

    class BrokenUpload(Upload):
        def next_chunk(self, num_retries=0):
            raise TimeoutError("ambiguous upload response")

    api.videos = lambda: SimpleNamespace(insert=lambda **_: BrokenUpload())
    with pytest.raises(TimeoutError):
        youtube.upload_one(api)
    youtube.upload_one(api)
    assert youtube.status()["uploads"][0]["state"] == "attention"


def test_ten_uploads_are_reserved_durably_in_a_rolling_window(tmp_path: Path) -> None:
    youtube = automation(tmp_path)
    rows = []
    with youtube.store.connection() as db:
        for i in range(11):
            db.execute(
                "INSERT INTO youtube_uploads(job_id,clip_id,run_id,title,publish_at) "
                "VALUES(?,?,?,?,?)",
                ("job", str(i), "run", "Title", f"future-{i}"),
            )
            rows.append({"job_id": "job", "clip_id": str(i), "session_uri": None})
    for row in rows[:10]:
        assert youtube.reserve_upload(row)
    assert not youtube.reserve_upload(rows[10])
    restarted = YouTube(youtube.studio)
    assert not restarted.reserve_upload(rows[10])
    with youtube.store.connection() as db:
        db.execute("UPDATE youtube_uploads SET started_at='2020-01-01T00:00:00+00:00'")
        db.execute("UPDATE youtube_settings SET upload_pause_until=NULL")
    assert restarted.reserve_upload(rows[10])


def test_youtube_daily_rejection_pauses_the_whole_queue_without_losing_clips(
    tmp_path: Path,
) -> None:
    from googleapiclient.errors import HttpError
    from httplib2 import Response

    youtube = automation(tmp_path)
    row = {"job_id": "job", "clip_id": "clip", "session_uri": None}
    with youtube.store.connection() as db:
        db.execute(
            "INSERT INTO youtube_uploads(job_id,clip_id,run_id,title,publish_at) VALUES(?,?,?,?,?)",
            ("job", "clip", "run", "Title", "future"),
        )
    assert youtube.reserve_upload(row)
    error = HttpError(
        Response({"status": "400"}), b'{"error":{"errors":[{"reason":"uploadLimitExceeded"}]}}'
    )
    assert youtube.defer_rejected_upload(error, row, None)
    assert youtube.status()["uploads"][0]["state"] == "queued"
    assert not youtube.reserve_upload(row)
    assert not youtube.defer_rejected_upload(error, row, "existing-session")
