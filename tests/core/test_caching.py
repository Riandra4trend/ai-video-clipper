"""Cache invalidation contract: each kind of change re-runs only the stages that depend on it.

Fingerprints are computed from configuration and upstream fingerprints only, so these tests
need no media and no models.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from clipper.config import AppConfig, deep_merge
from clipper.pipeline.factory import create_job, make_pipeline, open_workspace
from clipper.pipeline.registry import ALL_STAGES, CONTEXT_STAGES, EVIDENCE_STAGES
from clipper.schemas.media import AudioStreamInfo, SourceVideo, VideoStreamInfo


def _source(tmp_path: Path, sha: str) -> SourceVideo:
    return SourceVideo(
        source_id=sha[:16],
        sha256=sha,
        path=str(tmp_path / "video.mp4"),
        file_size=1,
        duration=600.0,
        container="mov,mp4",
        video=VideoStreamInfo(
            index=0,
            codec="h264",
            width=1920,
            height=1080,
            fps=30.0,
            avg_frame_rate="30/1",
            r_frame_rate="30/1",
        ),
        audio=AudioStreamInfo(index=1, codec="aac", sample_rate=48000, channels=2),
        ingested_at=datetime.now(UTC),
    )


@pytest.fixture
def base(tmp_path: Path) -> dict[str, Any]:
    return {
        "paths": {"workspace": str(tmp_path / "ws")},
        "reasoning": {"backend": "heuristic"},
        "asr": {"device": "cpu"},
    }


def _fingerprints(tmp_path: Path, data: dict[str, Any], sha: str = "a" * 64) -> dict[str, str]:
    cfg = AppConfig.model_validate(data)
    ws = open_workspace(cfg)
    source = _source(tmp_path, sha)
    ws.save_source(source)
    job = create_job(ws, source, cfg, job_id="job-test")
    try:
        plan = make_pipeline(ws, cfg, source, job).plan(["render"])
        return {p.stage: p.fingerprint for p in plan}
    finally:
        ws.close()


def _changed(tmp_path: Path, base: dict[str, Any], override: dict[str, Any]) -> set[str]:
    before = _fingerprints(tmp_path, base)
    after = _fingerprints(tmp_path, deep_merge(base, override))
    return {s for s in ALL_STAGES if before[s] != after[s]}


def test_subtitle_style_change_only_rerenders(tmp_path: Path, base: dict[str, Any]) -> None:
    changed = _changed(tmp_path, base, {"render": {"subtitles": {"highlight_color": "#00FF00"}}})
    assert changed == {"render"}


def test_aspect_change_only_reframes_and_rerenders(tmp_path: Path, base: dict[str, Any]) -> None:
    assert _changed(tmp_path, base, {"render": {"aspects": ["9:16"]}}) == {"framing", "render"}


def test_profile_change_never_touches_extraction(tmp_path: Path, base: dict[str, Any]) -> None:
    changed = _changed(tmp_path, base, {"profile": {"target_audience": "physicians"}})
    assert changed
    assert not changed & set(EVIDENCE_STAGES + CONTEXT_STAGES)


def test_weight_change_starts_at_ranking(tmp_path: Path, base: dict[str, Any]) -> None:
    changed = _changed(tmp_path, base, {"scoring": {"weights": {"hook": 0.5, "novelty": 0.5}}})
    assert "rank" in changed
    assert not changed & {*EVIDENCE_STAGES, *CONTEXT_STAGES, "candidates", "discovery", "verify"}


def test_new_source_invalidates_everything(tmp_path: Path, base: dict[str, Any]) -> None:
    before = _fingerprints(tmp_path, base, sha="a" * 64)
    after = _fingerprints(tmp_path, base, sha="b" * 64)
    assert all(before[s] != after[s] for s in ALL_STAGES)
