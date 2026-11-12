"""Crop geometry, camera smoothing and layout selection (pure, no media)."""

from __future__ import annotations

import itertools

import pytest

from clipper.config import RenderConfig, TrackingConfig
from clipper.render.compositor import (
    base_window,
    clamp_center,
    interpolate_path,
    window_rect,
)
from clipper.render.framing import (
    MIN_SEGMENT_S,
    PathGeom,
    PlanInputs,
    ShotSpan,
    layout_policy,
    plan_clip,
    smooth_path,
)
from clipper.schemas.edl import CropKey, FramingPlan, SubtitleWord
from clipper.schemas.visual import FaceDet, FrameSample

SRC = (1920, 1080)
PORTRAIT = (1080, 1920)


def face(track: int, cx: float, cy: float = 0.4, w: float = 0.08, h: float = 0.15) -> FaceDet:
    return FaceDet(track=track, x=cx - w / 2, y=cy - h / 2, w=w, h=h, score=0.9)


def samples(duration: float, fps: float, faces_at, active_at=None) -> list[FrameSample]:  # type: ignore[no-untyped-def]
    out = []
    for i in range(int(duration * fps) + 1):
        t = i / fps
        out.append(
            FrameSample(t=t, faces=faces_at(t), active_track=active_at(t) if active_at else None)
        )
    return out


def words_for(spans: list[tuple[float, float, str]]) -> list[SubtitleWord]:
    out: list[SubtitleWord] = []
    for s, e, spk in spans:
        t = s
        while t + 0.3 <= e:
            out.append(
                SubtitleWord(text="word", start=t, end=t + 0.25, speaker=spk, source_word=len(out))
            )
            t += 0.3
    return out


def assert_contiguous(plan: FramingPlan, duration: float) -> None:
    segs = plan.segments
    assert segs[0].start == 0.0
    assert segs[-1].end == pytest.approx(duration)
    for a, b in itertools.pairwise(segs):
        assert a.end == b.start
    for s in segs:
        assert s.end - s.start >= min(MIN_SEGMENT_S, duration) - 1e-6


# ---------------------------------------------------------------- geometry


def test_base_window_fits_aspect_inside_source() -> None:
    w, h = base_window(*SRC, 9 / 16)
    assert h == pytest.approx(1.0)
    assert w * SRC[0] / (h * SRC[1]) == pytest.approx(9 / 16)
    # Wider target than source (16:9 out of 4:3) is limited by the width instead.
    w2, h2 = base_window(1440, 1080, 16 / 9)
    assert w2 == pytest.approx(1.0)
    assert (w2 * 1440) / (h2 * 1080) == pytest.approx(16 / 9)


def test_zoom_shrinks_window_and_center_is_clamped() -> None:
    x, y, w, h = window_rect(CropKey(t=0, cx=0.0, cy=0.5, zoom=2.0), *SRC, 9 / 16)
    assert w == pytest.approx(base_window(*SRC, 9 / 16)[0] / 2)
    assert h == pytest.approx(0.5)
    assert x == pytest.approx(0.0)  # clamped against the left edge
    assert y >= 0.0 and y + h <= 1.0
    cx, cy = clamp_center(1.2, -0.3, 0.3, 0.4)
    assert (cx, cy) == pytest.approx((0.85, 0.2))


def test_interpolation_is_linear_and_held_outside_keys() -> None:
    path = [CropKey(t=1.0, cx=0.2, cy=0.5, zoom=1.0), CropKey(t=3.0, cx=0.6, cy=0.7, zoom=2.0)]
    mid = interpolate_path(path, 2.0)
    assert (mid.cx, mid.cy, mid.zoom) == pytest.approx((0.4, 0.6, 1.5))
    assert interpolate_path(path, 0.0).cx == pytest.approx(0.2)
    assert interpolate_path(path, 9.0).cx == pytest.approx(0.6)


# ---------------------------------------------------------------- smoothing


def _targets(points: list[tuple[float, float]]):  # type: ignore[no-untyped-def]
    box = (0.0, 0.3, 0.01, 0.01)
    return [(t, (x, 0.5), (x - 0.04, box[1], 0.08, 0.15)) for t, x in points]


def test_dead_zone_holds_still_under_jitter() -> None:
    tc = TrackingConfig()
    pts = [(i * 0.125, 0.5 + (0.025 if i % 2 else -0.025)) for i in range(80)]
    path, jumps = smooth_path(_targets(pts), PathGeom(*SRC, 9 / 16), tc, 0.0, 10.0)
    xs = {round(x, 6) for _, x, _ in path}
    assert len(xs) == 1
    assert not jumps


def test_pan_respects_speed_limit() -> None:
    tc = TrackingConfig(max_speed=0.2, dead_zone=0.02, smoothing_s=0.1)
    pts = [(i * 0.125, 0.35 if i < 8 else 0.42) for i in range(80)]
    path, _ = smooth_path(_targets(pts), PathGeom(*SRC, 9 / 16), tc, 0.0, 10.0)
    for (t0, x0, _), (t1, x1, _) in itertools.pairwise(path):
        if t1 > t0:
            # small move: the face stays inside the window, so the speed limit governs
            assert abs(x1 - x0) <= tc.max_speed * (t1 - t0) + 1e-9
    assert path[-1][1] == pytest.approx(0.42, abs=tc.dead_zone)


def test_scene_cut_is_a_hard_cut_not_a_pan() -> None:
    d = 8.0
    smp = samples(
        d,
        8,
        lambda t: [face(0 if t < 4 else 1, 0.2 if t < 4 else 0.8)],
        lambda t: 0 if t < 4 else 1,
    )
    inp = PlanInputs(
        duration=d,
        samples=smp,
        shots=[ShotSpan(0, 4, "closeup"), ShotSpan(4, 8, "closeup")],
        words=words_for([(0, 8, "A")]),
    )
    plan = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig())
    assert_contiguous(plan, d)
    assert [s.start for s in plan.segments] == [0.0, 4.0]
    first, second = plan.segments
    assert all(abs(k.cx - 0.2) < 0.12 for k in first.panels[0].path)
    assert all(abs(k.cx - 0.8) < 0.12 for k in second.panels[0].path)
    assert plan.subject_coverage == pytest.approx(1.0)


def test_far_jump_inside_a_shot_becomes_a_cut() -> None:
    d = 8.0
    smp = samples(d, 8, lambda t: [face(0, 0.2 if t < 4 else 0.85)], lambda t: 0)
    inp = PlanInputs(
        duration=d, samples=smp, shots=[ShotSpan(0, d, "medium")], words=words_for([(0, 8, "A")])
    )
    plan = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig())
    assert_contiguous(plan, d)
    assert len(plan.segments) == 2
    assert "hard cut" in plan.segments[1].reason


# ---------------------------------------------------------------- layouts


def test_screen_shot_uses_fit() -> None:
    d = 6.0
    smp = samples(d, 2, lambda t: [face(0, 0.85, w=0.05, h=0.08)], lambda t: 0)
    inp = PlanInputs(
        duration=d, samples=smp, shots=[ShotSpan(0, d, "screen")], words=words_for([(0, 6, "A")])
    )
    plan = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig())
    assert [s.layout for s in plan.segments] == ["fit"]
    assert plan.method == "preserve"


def test_alternating_far_apart_speakers_use_split() -> None:
    d = 12.0
    who = lambda t: 0 if int(t // 3) % 2 == 0 else 1  # noqa: E731
    smp = samples(d, 4, lambda t: [face(0, 0.2), face(1, 0.8)], who)
    spans = [(k * 3.0, k * 3.0 + 3.0, "A" if k % 2 == 0 else "B") for k in range(4)]
    inp = PlanInputs(
        duration=d,
        samples=smp,
        shots=[ShotSpan(0, d, "multi")],
        words=words_for(spans),
        speaker_tracks={"A": 0, "B": 1},
    )
    plan = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig())
    assert [s.layout for s in plan.segments] == ["split"]
    top, bottom = plan.segments[0].panels
    assert (top.track, bottom.track) == (0, 1)  # left face on top
    assert top.dest == (0.0, 0.0, 1.0, 0.5) and bottom.dest == (0.0, 0.5, 1.0, 0.5)
    assert plan.subject_coverage == pytest.approx(1.0)
    no_split = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig(allow_split=False))
    assert {s.layout for s in no_split.segments} == {"crop"}
    assert len(no_split.segments) == 4  # hard cut on every speaker change
    assert_contiguous(no_split, d)


def test_short_interjection_does_not_switch_subject() -> None:
    d = 10.0
    who = lambda t: 1 if 5.0 <= t < 5.5 else 0  # noqa: E731
    smp = samples(d, 8, lambda t: [face(0, 0.2), face(1, 0.8)], who)
    inp = PlanInputs(
        duration=d,
        samples=smp,
        shots=[ShotSpan(0, d, "multi")],
        words=words_for([(0, 10, "A")]),
        speaker_tracks={},
    )
    plan = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig())
    assert len(plan.segments) == 1
    assert plan.segments[0].panels[0].track == 0


def test_same_aspect_landscape_is_full_and_portrait_source_is_fit() -> None:
    rc = RenderConfig()
    assert layout_policy(1920, 1080, 1920, 1080, rc, None) == "full"
    assert layout_policy(1280, 720, 1920, 1080, rc, None) == "full"
    assert layout_policy(1080, 1920, 1920, 1080, rc, None) == "fit"
    assert layout_policy(1440, 1080, 1920, 1080, rc, None) == "track"
    assert layout_policy(1920, 1080, 1080, 1920, rc, "fit") == "fit"
    inp = PlanInputs(duration=5.0, samples=[], shots=[], face_source="none")
    plan = plan_clip("c", "16:9", (1920, 1080), (1280, 720), inp, rc)
    assert [s.layout for s in plan.segments] == ["full"]


def test_review_override_and_no_face_data_fallbacks() -> None:
    d = 6.0
    smp = samples(d, 2, lambda t: [face(0, 0.5)], lambda t: 0)
    inp = PlanInputs(
        duration=d, samples=smp, shots=[ShotSpan(0, d, "closeup")], words=words_for([(0, 6, "A")])
    )
    manual = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig(), override="fit")
    assert manual.method == "manual" and [s.layout for s in manual.segments] == ["fit"]
    blind = PlanInputs(duration=d, samples=[], shots=[ShotSpan(0, d, None)], face_source="none")
    center = plan_clip("c", "9:16", PORTRAIT, SRC, blind, RenderConfig())
    assert center.method == "center"
    assert center.segments[0].panels[0].path[0].cx == pytest.approx(0.5)
    faceless = PlanInputs(
        duration=d, samples=samples(d, 2, lambda t: []), shots=[ShotSpan(0, d, "empty")]
    )
    assert [
        s.layout for s in plan_clip("c", "9:16", PORTRAIT, SRC, faceless, RenderConfig()).segments
    ] == ["fit"]


def test_short_shots_are_absorbed_and_segments_cover_clip() -> None:
    d = 9.0
    shots = [ShotSpan(0, 3, "closeup"), ShotSpan(3, 3.6, "screen"), ShotSpan(3.6, 9, "closeup")]
    smp = samples(d, 4, lambda t: [face(0, 0.5)], lambda t: 0)
    inp = PlanInputs(duration=d, samples=smp, shots=shots, words=words_for([(0, 9, "A")]))
    plan = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig())
    assert_contiguous(plan, d)
    assert all(s.layout == "crop" for s in plan.segments)


def test_offscreen_question_shows_both_listeners_then_cuts_to_answer() -> None:
    d = 14.0
    # 0-6 s: off-camera interviewer (no on-screen active face); 6.5-14 s: track 1 answers.
    who = lambda t: 1 if t >= 6.5 else None  # noqa: E731
    smp = samples(d, 8, lambda t: [face(0, 0.25), face(1, 0.75)], who)
    words = words_for([(0.0, 6.0, "HOST"), (6.5, 14.0, "GUEST")])
    inp = PlanInputs(duration=d, samples=smp, shots=[ShotSpan(0, d, "multi")], words=words)
    plan = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig())
    assert_contiguous(plan, d)
    assert [s.layout for s in plan.segments] == ["split", "crop"]
    assert plan.segments[1].panels[0].track == 1
    assert plan.segments[1].start == pytest.approx(6.4, abs=0.05)  # cut on the answer onset
    fit = plan_clip("c", "9:16", PORTRAIT, SRC, inp, RenderConfig(allow_split=False))
    assert [s.layout for s in fit.segments] == ["fit", "crop"]
