"""Scene detection, keyframes, face detection/tracking and shot typing on synthetic video."""

from __future__ import annotations

import itertools
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from clipper.config import AppConfig, ScenesConfig, VisionConfig
from clipper.media.ffmpeg import Tools
from clipper.pipeline.factory import make_pipeline, open_workspace, register_source
from clipper.schemas.visual import FrameSample, SceneAnalysis
from clipper.vision.dense import analyze_span
from clipper.vision.faces import get_detector
from clipper.vision.scenes import detect_cuts
from clipper.vision.shots import classify_shot, screen_score

FACE = Path(__file__).resolve().parents[1] / "fixtures" / "face.jpg"


def _ffmpeg(tools: Tools, *args: str) -> None:
    subprocess.run([tools.ffmpeg, "-nostdin", "-y", "-loglevel", "error", *args], check=True)


def _encode(out: Path) -> list[str]:
    return ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)]


def _moving_face_video(tools: Tools, out: Path) -> Path:
    # Face (~100 px wide) slides left -> right over a 640x360 canvas: x = 40 + 110 t.
    _ffmpeg(
        tools,
        "-f",
        "lavfi",
        "-i",
        "color=c=0x506070:s=640x360:r=25:d=4",
        "-loop",
        "1",
        "-i",
        str(FACE),
        "-filter_complex",
        "[1]scale=100:-2[f];[0][f]overlay=x='40+110*t':y=100:shortest=1",
        "-t",
        "4",
        *_encode(out),
    )
    return out


def _two_face_video(tools: Tools, out: Path) -> Path:
    _ffmpeg(
        tools,
        "-f",
        "lavfi",
        "-i",
        "color=c=0x605040:s=640x360:r=25:d=3",
        "-loop",
        "1",
        "-i",
        str(FACE),
        "-filter_complex",
        "[1]scale=110:-2,split[a][b];[b]hflip[bf];"
        "[0][a]overlay=x='90+5*sin(2*PI*t)':y='90+3*sin(3*t)':shortest=1[l];"
        "[l][bf]overlay=x='430+4*sin(5*t)':y=95",
        "-t",
        "3",
        *_encode(out),
    )
    return out


def _segments_video(tools: Tools, out: Path, with_audio: bool = False) -> Path:
    """Four visually distinct 2 s segments at 60 fps (exercises the frame-step path)."""
    srcs = ["testsrc2", "color=c=red", "mandelbrot", "smptebars"]
    args: list[str] = []
    for s in srcs:
        sep = ":" if "=" in s else "="
        args += ["-f", "lavfi", "-t", "2", "-i", f"{s}{sep}s=320x180:r=60"]
    graph = "".join(f"[{i}:v]" for i in range(len(srcs))) + f"concat=n={len(srcs)}:v=1:a=0"
    if with_audio:
        args += ["-f", "lavfi", "-t", "8", "-i", "sine=frequency=440:sample_rate=48000"]
    _ffmpeg(
        tools,
        *args,
        "-filter_complex",
        graph,
        *(["-c:a", "aac"] if with_audio else []),
        *_encode(out),
    )
    return out


def _track_ids(samples: list[FrameSample]) -> set[int]:
    return {f.track for s in samples for f in s.faces if f.track >= 0}


# ------------------------------------------------------------------ scenes


@pytest.mark.media
def test_cuts_between_distinct_segments_are_found_within_100ms(
    tools: Tools, tmp_path: Path
) -> None:
    video = _segments_video(tools, tmp_path / "seg.mp4")
    det = detect_cuts(tools, video, fps=60.0, src_size=(320, 180), duration=8.0, cfg=ScenesConfig())
    assert len(det.cuts) == 3
    for got, want in zip(det.cuts, [2.0, 4.0, 6.0], strict=True):
        assert abs(got - want) <= 0.1


@pytest.mark.media
def test_video_without_cuts_is_one_scene(tools: Tools, tmp_path: Path) -> None:
    video = tmp_path / "flat.mp4"
    _ffmpeg(tools, "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=5", *_encode(video))
    det = detect_cuts(tools, video, fps=30.0, src_size=(320, 180), duration=5.0, cfg=ScenesConfig())
    assert det.cuts == []


@pytest.mark.media
def test_scenes_stage_writes_contiguous_scenes_and_keyframes(
    tools: Tools, cfg: AppConfig, tmp_path: Path
) -> None:
    video = _segments_video(tools, tmp_path / "seg.mp4", with_audio=True)
    ws = open_workspace(cfg)
    src = register_source(ws, cfg, video)
    out = make_pipeline(ws, cfg, src).ensure("scenes")
    result = out.load("scenes.json", SceneAnalysis)
    assert len(result.scenes) == 4
    assert result.scenes[0].start == 0.0
    assert result.scenes[-1].end == pytest.approx(src.duration, abs=1e-3)
    for a, b in zip(result.scenes, result.scenes[1:], strict=False):
        assert a.end == b.start
    by_scene = {k.scene for k in result.keyframes if k.reason == "scene"}
    assert by_scene == {0, 1, 2, 3}
    for k in result.keyframes:
        sc = result.scenes[k.scene]
        assert sc.start <= k.t < sc.end
        img = cv2.imdecode(np.fromfile(out.path(k.path), np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.shape[1] == k.width == 320
    again = make_pipeline(ws, cfg, src).ensure("scenes")
    assert again.cache_hit


# ------------------------------------------------------------------ faces + tracking


@pytest.mark.media
@pytest.mark.models
def test_moving_face_is_detected_and_followed_by_one_track(
    tools: Tools, cfg: AppConfig, tmp_path: Path
) -> None:
    video = _moving_face_video(tools, tmp_path / "move.mp4")
    samples = analyze_span(
        tools, cfg.vision, cfg.models_dir, video, start=0.0, end=4.0, fps=8.0, speech=None
    )
    assert len(samples) == 32
    with_face = [s for s in samples if len(s.faces) == 1]
    assert len(with_face) >= 0.9 * len(samples)
    assert len(_track_ids(samples)) == 1
    for s in with_face:
        face = s.faces[0]
        expected_cx = (40 + 110 * s.t + 50) / 640
        assert abs(face.cx - expected_cx) < 0.05
        assert s.active_track == face.track  # the only face during "speech"
    xs = [s.faces[0].cx for s in with_face]
    assert all(b > a for a, b in itertools.pairwise(xs))


@pytest.mark.media
@pytest.mark.models
def test_two_faces_side_by_side_get_two_stable_tracks(
    tools: Tools, cfg: AppConfig, tmp_path: Path
) -> None:
    video = _two_face_video(tools, tmp_path / "two.mp4")
    samples = analyze_span(
        tools, cfg.vision, cfg.models_dir, video, start=0.0, end=3.0, fps=8.0, speech=None
    )
    ids = _track_ids(samples)
    assert len(ids) == 2
    sides: dict[int, set[bool]] = {}
    for s in samples:
        for f in s.faces:
            sides.setdefault(f.track, set()).add(f.cx < 0.5)
    assert all(len(v) == 1 for v in sides.values())  # a track never jumps sides
    assert sum(len(s.faces) == 2 for s in samples) >= 0.9 * len(samples)
    # With two faces, mouth activity is measured on each face crop.
    faces = [f for s in samples for f in s.faces]
    assert sum(f.mouth is not None for f in faces) >= 0.8 * len(faces)


# ------------------------------------------------------------------ shots


def _slide() -> np.ndarray:
    img = np.full((360, 640, 3), 255, np.uint8)
    cv2.putText(
        img,
        "Quarterly results",
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    for i, line in enumerate(
        [
            "Revenue up 12% year over year",
            "Two new markets opened",
            "Churn down to 3.1 percent",
            "Hiring plan for next quarter",
        ]
    ):
        y = 130 + 50 * i
        cv2.circle(img, (55, y - 8), 6, (40, 40, 40), -1)
        cv2.putText(img, line, (75, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def _face_frame() -> np.ndarray:
    face = cv2.imread(str(FACE))
    assert face is not None
    frame = np.full((360, 640, 3), (90, 110, 120), np.uint8)
    noise = np.random.default_rng(0).normal(0, 6, frame.shape)
    frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
    face = cv2.resize(face, (260, 299))
    frame[30:329, 190:450] = face
    return frame


@pytest.mark.models
@pytest.mark.parametrize("backend", ["yunet", "mediapipe"])
def test_detector_backends_find_the_face_where_it_is(backend: str, cfg: AppConfig) -> None:
    frame = _face_frame()  # face image pasted at x 190..450, y 30..329 of 640x360
    vcfg = VisionConfig.model_validate({"detector": backend})
    faces = get_detector(vcfg, cfg.models_dir).detect(frame)
    assert len(faces) == 1
    f = faces[0]
    assert 190 / 640 < f.cx < 450 / 640 and 30 / 360 < f.cy < 329 / 360
    assert 0.6 <= f.score <= 1.0
    assert f.x >= 0.0 and f.x + f.w <= 1.0 and f.y >= 0.0 and f.y + f.h <= 1.0


@pytest.mark.models
def test_shot_classifier_screen_for_slides_not_for_faces(cfg: AppConfig) -> None:
    slide = _slide()
    s_slide = screen_score(slide)
    assert s_slide >= 0.5
    assert classify_shot(0, 0.0, s_slide) == "screen"

    frame = _face_frame()
    faces = get_detector(VisionConfig(), cfg.models_dir).detect(frame)
    assert len(faces) == 1
    s_face = screen_score(frame)
    assert s_face < s_slide
    shot = classify_shot(len(faces), max(f.h for f in faces), s_face)
    assert shot in {"closeup", "medium"}
