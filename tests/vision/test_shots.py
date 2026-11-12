"""Per-scene shot summaries from compact samples (no media)."""

from __future__ import annotations

from clipper.schemas.visual import FaceDet, FrameSample, Scene
from clipper.vision.shots import FrameStats, summarize_shots


def _sample(t: float, n_faces: int, h: float = 0.08) -> FrameSample:
    faces = [
        FaceDet(track=i, x=0.1 + 0.3 * i, y=0.2, w=h * 0.56, h=h, score=0.8) for i in range(n_faces)
    ]
    return FrameSample(t=t, faces=faces)


def test_flickering_distant_faces_are_not_an_empty_shot() -> None:
    # Faces detected in 40% of samples (small, distant): typed by the faces, not "empty".
    samples = [_sample(i * 0.5, 2 if i % 5 < 2 else 0) for i in range(20)]
    stats = [FrameStats(t=s.t, screen=0.0, motion=0.01) for s in samples]
    (shot,) = summarize_shots([Scene(i=0, start=0.0, end=10.0)], samples, stats)
    assert shot.face_count == 0  # the literal mode is still reported
    assert shot.shot_type == "multi"


def test_rare_false_positive_face_leaves_scene_empty() -> None:
    samples = [_sample(i * 0.5, 1 if i == 3 else 0) for i in range(20)]
    stats = [FrameStats(t=s.t, screen=0.1, motion=0.0) for s in samples]
    (shot,) = summarize_shots([Scene(i=0, start=0.0, end=10.0)], samples, stats)
    assert shot.shot_type == "empty"


def test_scene_shorter_than_sample_interval_borrows_nearest_sample() -> None:
    samples = [_sample(0.0, 1, 0.4), _sample(0.5, 0)]
    stats = [FrameStats(t=s.t, screen=0.0, motion=None) for s in samples]
    scenes = [
        Scene(i=0, start=0.0, end=0.1),
        Scene(i=1, start=0.1, end=0.3),
        Scene(i=2, start=0.3, end=1.0),
    ]
    shots = summarize_shots(scenes, samples, stats)
    assert [s.shot_type for s in shots] == ["closeup", "closeup", "empty"]
