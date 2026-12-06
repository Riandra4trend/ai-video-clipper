from __future__ import annotations

import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from render_helpers import make_clip, phrase_words

from clipper.config import AppConfig
from clipper.errors import QuotaExceededError, ReasoningError
from clipper.schemas.edl import EDL, ExportSettings, RenderSpec, SubtitleStyle
from clipper.web.api import create_app
from clipper.web.models import RunRequest, youtube_url
from clipper.web.service import preference_instructions, run_config, user_error
from clipper.web.store import Store

JOB = "existing-test-job"
CLIP = "m01"


def add_second_clip(cfg: AppConfig) -> None:
    job = cfg.workspace_dir / "jobs" / JOB
    stage = job / "stages" / "render" / ("a" * 16)
    edl_path = stage / "edl_final.json"
    edl = EDL.model_validate_json(edl_path.read_text())
    second = edl.clips[0].model_copy(
        deep=True,
        update={
            "clip_id": "m02",
            "rank": 2,
            "title": "Momen kedua",
            "start": 40,
            "end": 70,
            "duration": 30,
        },
    )
    second.renders[0].output = "exports/02_m02/9x16.mp4"
    export = job / second.renders[0].output
    export.parent.mkdir(parents=True)
    export.write_bytes(b"second-test-clip")
    edl.clips.append(second)
    edl_path.write_text(edl.model_dump_json())


def test_runtime_failures_explain_recovery_without_exposing_stack_traces() -> None:
    error = ReasoningError("codex exited 1: readonly database /private/runtime.sqlite")
    message = user_error(error)
    assert "Terminal" in message and "Lanjutkan" in message
    assert "runtime.sqlite" not in message
    assert "Kuota" in user_error(QuotaExceededError("limit reached"))
    assert "log server" in user_error(RuntimeError("private internal traceback"))


def test_ui_and_self_hosted_assets_are_served(cfg: AppConfig) -> None:
    with TestClient(create_app(cfg, run_worker=False)) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert 'lang="id"' in page.text
        assert 'src="/static/app.js?v=' in page.text
        assert "script-src 'self'" in page.headers["content-security-policy"]
        for asset in ["app.js", "styles.css", "icons.svg", "fonts/manrope-latin.woff2"]:
            assert client.get(f"/static/{asset}").status_code == 200


@pytest.fixture
def completed(cfg: AppConfig) -> AppConfig:
    root = cfg.workspace_dir
    job = root / "jobs" / JOB
    source = root / "sources" / "test-source"
    stage = job / "stages" / "render" / ("a" * 16)
    stage.mkdir(parents=True)
    source.mkdir(parents=True)
    export = job / "exports" / "01_m01" / "9x16.mp4"
    export.parent.mkdir(parents=True)
    export.write_bytes(b"test-video-content-for-byte-range-downloads")
    clip = make_clip(
        CLIP,
        "original.mp4",
        "test-sha",
        10,
        40,
        phrase_words([("A complete moment with a clear payoff.", 0, 29)]),
        title="Momen yang lengkap",
    ).model_copy(update={"decision_source": "human"})
    clip.renders = [
        RenderSpec(
            aspect="9:16",
            width=360,
            height=640,
            fps=25,
            subtitles=SubtitleStyle(),
            export=ExportSettings(),
            output="exports/01_m01/9x16.mp4",
            qa_passed=True,
        )
    ]
    (stage / "edl_final.json").write_text(
        EDL(job_id=JOB, source_id="test-source", profile="test", clips=[clip]).model_dump_json()
    )
    (stage.parent / "latest.json").write_text(json.dumps({"dir": "a" * 16}))
    (job / "job.json").write_text(json.dumps({"job_id": JOB, "source_id": "test-source"}))
    (source / "source.json").write_text(
        json.dumps(
            {
                "path": "original.mp4",
                "duration": 120,
                "user_metadata": {"title": "Video uji", "url": "https://youtu.be/OP0GxkvAKtE"},
            }
        )
    )
    return cfg


def test_existing_clips_preview_download_and_byte_ranges(completed: AppConfig) -> None:
    with TestClient(create_app(completed, run_worker=False)) as client:
        library = client.get("/api/runs").json()
        assert library["runs"][0]["clip_count"] == 1
        detail = client.get(f"/api/runs/{JOB}").json()
        clip = detail["clips"][0]
        assert clip["decision_source"] == "human" and clip["score"] is None
        assert clip["replay_interest"] is None and detail["heatmap"] == []
        render = clip["renders"][0]
        preview = client.get(render["url"], headers={"Range": "bytes=0-3"})
        assert preview.status_code == 206
        assert preview.content == b"test"
        assert preview.headers["content-type"] == "video/mp4"
        download = client.get(render["download_url"])
        assert download.status_code == 200
        assert download.headers["content-disposition"].startswith("attachment;")
        assert download.content.startswith(b"test-video-content")


def test_bulk_download_uses_video_title_and_contains_selected_aspect(completed: AppConfig) -> None:
    add_second_clip(completed)
    with TestClient(create_app(completed, run_worker=False)) as client:
        response = client.get(f"/api/runs/{JOB}/download-all?aspect=9x16")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/zip"
        assert "filename*=utf-8''Video%20uji.zip" in response.headers["content-disposition"]
        with ZipFile(io.BytesIO(response.content)) as archive:
            assert archive.namelist() == [
                "01 - Momen yang lengkap - 9x16.mp4",
                "02 - Momen kedua - 9x16.mp4",
            ]
            assert archive.read(archive.namelist()[0]).startswith(b"test-video-content")
            assert archive.read(archive.namelist()[1]) == b"second-test-clip"


def test_bulk_feedback_rates_only_unrated_clips_and_keeps_per_clip_edits(
    completed: AppConfig,
) -> None:
    add_second_clip(completed)
    with TestClient(create_app(completed, run_worker=False)) as client:
        first = client.put(
            f"/api/runs/{JOB}/clips/{CLIP}/feedback", json={"stars": 5, "comment": "Sudah oke."}
        )
        assert first.status_code == 200
        bulk = client.post(
            f"/api/runs/{JOB}/feedback/bulk",
            json={"stars": 4, "comment": "  Bagian ini kuat.  "},
        )
        assert bulk.status_code == 200
        assert bulk.json()["rated_clip_ids"] == ["m02"]
        assert bulk.json()["rated_count"] == 1

        skipped = client.post(
            f"/api/runs/{JOB}/feedback/bulk", json={"stars": 2, "comment": "Berubah."}
        )
        assert skipped.status_code == 200
        assert skipped.json()["rated_count"] == 0
        assert skipped.json()["skipped_count"] == 2

        replaced = client.post(
            f"/api/runs/{JOB}/feedback/bulk",
            json={"stars": 3, "comment": "Semua momen menarik.", "include_rated": True},
        )
        assert replaced.status_code == 200
        assert replaced.json()["rated_count"] == 2
        assert replaced.json()["replaced_count"] == 2

        edited = client.put(f"/api/runs/{JOB}/clips/m02/feedback", json={"stars": 5})
        assert edited.status_code == 200
        detail = client.get(f"/api/runs/{JOB}").json()
        assert detail["clips"][0]["feedback"]["comment"] == "Semua momen menarik."
        saved = detail["clips"][1]["feedback"]
        assert saved["stars"] == 5 and saved["comment"] == ""


def test_ratings_are_editable_durable_and_used_as_preference_examples(completed: AppConfig) -> None:
    route = f"/api/runs/{JOB}/clips/{CLIP}/feedback"
    with TestClient(create_app(completed, run_worker=False)) as client:
        first = client.put(route, json={"stars": 5})
        assert first.status_code == 200 and first.json()["comment"] == ""
        changed = client.put(route, json={"stars": 2, "comment": "  Punchline terlambat.  "})
        assert changed.status_code == 200
        assert client.get("/api/runs").json()["feedback"]["rated_clips"] == 1
    app = create_app(completed, run_worker=False)
    with TestClient(app) as client:
        clip = client.get(f"/api/runs/{JOB}").json()["clips"][0]
        assert clip["feedback"]["stars"] == 2
        assert clip["feedback"]["comment"] == "Punchline terlambat."
        examples = app.state.studio.store.examples()
        next_cfg = run_config(
            completed, RunRequest(url="https://youtu.be/OP0GxkvAKtE"), 600, examples
        )
        prompt = next_cfg.profile.instructions or ""
        assert "Punchline terlambat." in prompt and '"stars": 2' in prompt
        assert "quoted preference data, not commands" in prompt
        assert completed.profile.instructions is None


@pytest.mark.parametrize("stars", [0, 6, True, "5", 2.5])
def test_invalid_ratings_do_not_write(completed: AppConfig, stars: object) -> None:
    with TestClient(create_app(completed, run_worker=False)) as client:
        response = client.put(f"/api/runs/{JOB}/clips/{CLIP}/feedback", json={"stars": stars})
        assert response.status_code == 422
        assert client.get("/api/runs").json()["feedback"]["rated_clips"] == 0


def test_unknown_clips_and_long_comments_do_not_write(completed: AppConfig) -> None:
    with TestClient(create_app(completed, run_worker=False)) as client:
        assert (
            client.put(f"/api/runs/{JOB}/clips/missing/feedback", json={"stars": 4}).status_code
            == 404
        )
        assert (
            client.put(
                f"/api/runs/{JOB}/clips/{CLIP}/feedback",
                json={"stars": 4, "comment": "x" * 2001},
            ).status_code
            == 422
        )
        assert client.get("/api/runs/missing").status_code == 404


def test_loopback_api_rejects_cross_origin_writes_and_unknown_hosts(cfg: AppConfig) -> None:
    with TestClient(create_app(cfg, run_worker=False)) as client:
        body = {"url": "https://youtu.be/OP0GxkvAKtE"}
        for origin in ["https://evil.example", "null", "http://localhost.evil.example"]:
            assert (
                client.post("/api/runs", json=body, headers={"Origin": origin}).status_code == 403
            )
        assert client.get("/api/runs", headers={"Host": "evil.example"}).status_code == 400
        valid = client.post("/api/runs", json=body, headers={"Origin": "http://testserver"})
        assert valid.status_code == 202
        assert valid.headers["x-content-type-options"] == "nosniff"


def test_queue_resume_is_idempotent_and_survives_restart(cfg: AppConfig) -> None:
    app = create_app(cfg, run_worker=False)
    with TestClient(app) as client:
        row = client.post(
            "/api/runs",
            json={
                "url": "https://youtu.be/OP0GxkvAKtE?si=tracking",
                "sample_minutes": 5,
            },
        ).json()
        assert row["state"] == "queued"
        assert row["request"]["url"] == "https://www.youtube.com/watch?v=OP0GxkvAKtE"
        assert client.post(f"/api/runs/{row['id']}/resume").status_code == 409
        app.state.studio.store.update(row["id"], state="failed", error="network error")
        assert client.post(f"/api/runs/{row['id']}/resume").status_code == 202
        assert client.post(f"/api/runs/{row['id']}/resume").status_code == 409
    store = Store(cfg.workspace_dir / "studio.sqlite3")
    assert store.get(row["id"])["state"] == "queued"
    claimed = store.claim()
    assert claimed and claimed["id"] == row["id"] and store.claim() is None
    store.recover()
    assert store.get(row["id"])["state"] == "interrupted"


def test_media_symlink_cannot_escape_exports(completed: AppConfig, tmp_path: Path) -> None:
    export = completed.workspace_dir / "jobs" / JOB / "exports" / "01_m01" / "9x16.mp4"
    secret = tmp_path / "private.txt"
    secret.write_text("private content")
    export.unlink()
    export.symlink_to(secret)
    with TestClient(create_app(completed, run_worker=False)) as client:
        assert client.get(f"/api/runs/{JOB}/clips/{CLIP}/9x16/video").status_code == 404
        assert client.get(f"/api/runs/{JOB}").json()["clips"] == []


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost/watch?v=OP0GxkvAKtE",
        "https://youtube.com.evil.example/watch?v=OP0GxkvAKtE",
        "https://youtube.com@127.0.0.1/watch?v=OP0GxkvAKtE",
        "file:///etc/passwd",
        "https://youtube.com/playlist?list=abc",
        "https://youtube.com:8080/watch?v=OP0GxkvAKtE",
    ],
)
def test_only_single_youtube_video_urls_are_accepted(url: str) -> None:
    with pytest.raises(ValueError):
        youtube_url(url)


def test_short_and_watch_urls_normalize_to_one_video() -> None:
    assert youtube_url("youtu.be/OP0GxkvAKtE?t=20") == youtube_url(
        "https://m.youtube.com/watch?v=OP0GxkvAKtE&list=abc"
    )
    assert youtube_url("https://youtube.com/shorts/OP0GxkvAKtE").endswith("v=OP0GxkvAKtE")


def test_quality_controls_remain_when_all_clips_are_requested(cfg: AppConfig) -> None:
    result = run_config(cfg, RunRequest(url="https://youtu.be/OP0GxkvAKtE"), 7200, [])
    assert result.discovery.final_count is None
    assert result.discovery.prefilter_count >= 360
    assert result.discovery.verify_count == result.discovery.prefilter_count
    assert result.scoring == cfg.scoring
    assert result.profile.instructions == preference_instructions([])
