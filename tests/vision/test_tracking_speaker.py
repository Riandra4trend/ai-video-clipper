"""Tracking association, active-speaker hysteresis and speaker->track mapping (no media)."""

from __future__ import annotations

import itertools
import math

import numpy as np

from clipper.schemas.transcript import SpeakerTurn, SpeechRegion
from clipper.schemas.visual import FaceDet, FrameSample
from clipper.vision.faces import RawFace
from clipper.vision.speaker import assign_active_speakers, map_speakers_to_tracks
from clipper.vision.tracking import FaceTracker, build_tracks, prune_and_renumber

FPS = 8.0


def _face(cx: float, cy: float, size: float = 0.12) -> RawFace:
    return RawFace(cx - size * 9 / 32, cy - size / 2, size * 9 / 16, size, 0.9)


def test_two_side_by_side_faces_keep_their_tracks_despite_jitter() -> None:
    rng = np.random.default_rng(0)
    tracker = FaceTracker()
    left, right = set(), set()
    for i in range(80):
        t = i / FPS
        faces = [
            _face(0.70 + rng.normal(0, 0.008), 0.30 + rng.normal(0, 0.008)),
            _face(0.30 + rng.normal(0, 0.008), 0.32 + rng.normal(0, 0.008)),
        ]
        if i % 2:  # detector output order must not matter
            faces.reverse()
        ids = tracker.update(t, faces)
        for f, tid in zip(faces, ids, strict=True):
            (left if f.cx < 0.5 else right).add(tid)
    assert len(left) == 1 and len(right) == 1 and left != right


def test_gap_within_one_second_continues_longer_gap_starts_new_track() -> None:
    tracker = FaceTracker()
    first = tracker.update(0.0, [_face(0.5, 0.4)])
    assert tracker.update(0.9, [_face(0.51, 0.4)]) == first  # missed detections for 0.9 s
    later = tracker.update(2.2, [_face(0.51, 0.4)])  # 1.3 s gap
    assert later != first


def test_scene_cut_splits_track_unless_framing_is_unchanged() -> None:
    tracker = FaceTracker()
    a = tracker.update(0.0, [_face(0.3, 0.4, 0.2)], scene=0)
    tracker.update(0.5, [_face(0.3, 0.4, 0.2)], scene=0)
    same = tracker.update(1.0, [_face(0.305, 0.4, 0.2)], scene=1)  # same static framing
    assert same == a
    moved = tracker.update(1.5, [_face(0.42, 0.45, 0.2)], scene=2)  # new framing after cut
    assert moved != a


def test_moving_face_is_followed_by_one_track() -> None:
    tracker = FaceTracker()
    ids = {tracker.update(i / FPS, [_face(0.1 + 0.05 * i, 0.4)])[0] for i in range(16)}
    assert len(ids) == 1


def test_single_frame_false_positives_are_untracked_and_ids_compacted() -> None:
    samples = [
        FrameSample(t=0.0, faces=[FaceDet(track=3, x=0, y=0, w=0.1, h=0.1, score=0.9)]),
        FrameSample(
            t=0.5,
            faces=[
                FaceDet(track=3, x=0, y=0, w=0.1, h=0.1, score=0.9),
                FaceDet(track=7, x=0.5, y=0, w=0.1, h=0.1, score=0.6),
            ],
        ),
    ]
    prune_and_renumber(samples, min_obs=2)
    assert [f.track for f in samples[1].faces] == [0, -1]
    assert [tr.id for tr in build_tracks(samples)] == [0]


# ------------------------------------------------------------------ active speaker


def _two_face_samples(
    mouth_a: list[float | None], mouth_b: list[float | None]
) -> list[FrameSample]:
    out = []
    for i, (ma, mb) in enumerate(zip(mouth_a, mouth_b, strict=True)):
        out.append(
            FrameSample(
                t=i / FPS,
                faces=[
                    FaceDet(track=0, x=0.2, y=0.3, w=0.08, h=0.14, score=0.9, mouth=ma),
                    FaceDet(track=1, x=0.6, y=0.3, w=0.10, h=0.16, score=0.9, mouth=mb),
                ],
            )
        )
    return out


def _talk(i: int, rng: np.random.Generator) -> float:
    return float(
        np.clip(0.3 + 0.25 * math.sin(2 * math.pi * 3.1 * i / FPS) + rng.normal(0, 0.05), 0, 1)
    )


def _listen(rng: np.random.Generator) -> float:
    return float(np.clip(0.04 + rng.normal(0, 0.004), 0, 1))


def _switches(samples: list[FrameSample]) -> int:
    seq = [s.active_track for s in samples]
    return sum(1 for a, b in itertools.pairwise(seq) if a != b)


def test_active_speaker_follows_talking_face_without_flicker() -> None:
    rng = np.random.default_rng(1)
    n = int(10 * FPS)
    a = [_talk(i, rng) if i < n // 2 else _listen(rng) for i in range(n)]
    b = [_listen(rng) if i < n // 2 else _talk(i, rng) for i in range(n)]
    b[16] = 0.6  # one-sample spike on the listener (a nod) must not steal the speaker
    samples = _two_face_samples(a, b)
    assign_active_speakers(samples, [SpeechRegion(start=0.0, end=10.0)])
    by_t = {s.t: s.active_track for s in samples}
    assert all(by_t[i / FPS] == 0 for i in range(4, 36))
    assert all(by_t[i / FPS] == 1 for i in range(48, n))
    assert _switches(samples) == 1


def test_hysteresis_holds_incumbent_when_both_move_similarly() -> None:
    rng = np.random.default_rng(2)
    n = int(12 * FPS)
    a = [_talk(i, rng) for i in range(n)]
    b = [_talk(i + 3, rng) for i in range(n)]
    samples = _two_face_samples(a, b)
    assign_active_speakers(samples, None)
    assert _switches(samples) <= 2
    assert all(s.active_track is not None for s in samples)


def test_no_speaker_outside_speech_and_single_face_wins_inside() -> None:
    samples = [
        FrameSample(t=i / FPS, faces=[FaceDet(track=0, x=0.4, y=0.3, w=0.1, h=0.2, score=0.9)])
        for i in range(40)
    ]
    assign_active_speakers(samples, [SpeechRegion(start=1.0, end=3.0)])
    for s in samples:
        assert s.active_track == (0 if 1.0 <= s.t < 3.0 else None)


def test_without_mouth_data_largest_central_face_is_low_confidence_fallback() -> None:
    samples = _two_face_samples([None] * 24, [None] * 24)
    fallbacks = assign_active_speakers(samples, None)
    assert fallbacks == 24
    assert {s.active_track for s in samples} == {1}  # track 1 is the larger face


# ------------------------------------------------------------------ speaker mapping


def test_map_speakers_to_tracks_by_co_occurrence() -> None:
    samples = []
    for i in range(120):
        t = i / FPS
        active = 0 if t < 5 else (1 if t < 10 else None)
        samples.append(FrameSample(t=t, active_track=active))
    samples[10].active_track = 1  # a stray mislabel lowers confidence, not the mapping
    turns = [
        SpeakerTurn(start=0.0, end=5.0, speaker="SPEAKER_00"),
        SpeakerTurn(start=5.0, end=10.0, speaker="SPEAKER_01"),
        SpeakerTurn(start=10.0, end=15.0, speaker="SPEAKER_02"),  # off-screen voice
    ]
    mapping = map_speakers_to_tracks(samples, turns)
    assert set(mapping) == {"SPEAKER_00", "SPEAKER_01"}
    assert mapping["SPEAKER_00"][0] == 0 and mapping["SPEAKER_01"][0] == 1
    assert 0.8 < mapping["SPEAKER_00"][1] < 1.0
    assert all(0.0 <= conf <= 1.0 for _, conf in mapping.values())


def test_map_speakers_omits_ambiguous_labels() -> None:
    samples = [FrameSample(t=i / FPS, active_track=i % 2) for i in range(80)]
    turns = [SpeakerTurn(start=0.0, end=10.0, speaker="SPEAKER_00")]
    assert map_speakers_to_tracks(samples, turns) == {}
