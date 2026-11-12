"""Active speaker estimation from mouth activity, and diarization label -> face track mapping.

Mouth *activity* (how fast the jaw moves around an instant), not openness, identifies the
talker: listeners hold smiles or slowly change expression, talkers articulate. Activity per
track is the mean ``|successive difference|`` of ``jawOpen`` in a window of +-0.5 s, widened
to >= 4 samples per side at sparse rates (+-2 s at the 2 fps source-level sampling: single
2 fps samples often catch a talker's mouth closed). The window's standard deviation is
deliberately not used: a smiling listener's slow expression changes give a larger std than a
quiet talker's articulation. Switching between faces uses hysteresis (the challenger must
beat the incumbent by a ratio for ``challenge_s``) and a minimum hold time so the crop does
not flicker between faces on every syllable. When no visible face moves its mouth for
``quiet_hold`` seconds during speech, the voice is treated as off-screen (None).

Defaults were tuned on the StarTalk ISS sample (two astronauts on camera, off-screen ground
interviewer; turns labelled from the NASA captions). 2 fps whole video: 88% of in-speech
samples of astronaut answers get a face (94% of those on the answer's dominant face) and 62%
of the interviewer's question samples are "no visible speaker". 8 fps spans (2 x 60 s):
94% / 100% / 82%.
"""

from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from clipper.schemas.transcript import SpeakerTurn, SpeechRegion
from clipper.schemas.visual import FaceDet, FrameSample


@dataclass(frozen=True)
class SpeakerParams:
    half_window: float = 0.5
    min_window_samples: int = 4  # per side; widens the window at sparse sample rates
    min_hold: float = 1.0
    switch_ratio: float = 1.3
    switch_margin: float = 0.005
    min_activity: float = 0.015
    quiet_hold: float = 2.0
    challenge_s: float = 0.5


def _median_dt(samples: Sequence[FrameSample]) -> float:
    if len(samples) < 2:
        return 1.0
    dts = sorted(b.t - a.t for a, b in itertools.pairwise(samples))
    return max(1e-3, dts[len(dts) // 2])


def mouth_activity(samples: Sequence[FrameSample], half_window: float) -> list[dict[int, float]]:
    """Per sample: ``{track: activity}`` for tracked faces with >= 2 mouth values in window."""
    series: dict[int, tuple[list[float], list[float]]] = {}
    for s in samples:
        for f in s.faces:
            if f.track >= 0 and f.mouth is not None:
                ts, vs = series.setdefault(f.track, ([], []))
                ts.append(s.t)
                vs.append(f.mouth)
    # Prefix sums of |successive differences| per track: every window query is O(log n).
    prefix: dict[int, list[float]] = {}
    for tid, (_ts, vs) in series.items():
        pd = [0.0]
        for i, v in enumerate(vs):
            pd.append(pd[-1] + (abs(v - vs[i - 1]) if i else 0.0))
        prefix[tid] = pd
    out: list[dict[int, float]] = []
    for s in samples:
        acts: dict[int, float] = {}
        for f in s.faces:
            if f.track < 0 or f.track not in series or f.track in acts:
                continue
            ts, _ = series[f.track]
            lo = bisect.bisect_left(ts, s.t - half_window - 1e-9)
            hi = bisect.bisect_right(ts, s.t + half_window + 1e-9)
            n = hi - lo
            if n < 2:
                continue
            pd = prefix[f.track]
            # successive diffs inside the window: value indices lo+1 .. hi-1
            acts[f.track] = (pd[hi] - pd[lo + 1]) / (n - 1)
        out.append(acts)
    return out


def _fallback_face(faces: Sequence[FaceDet], current: int | None) -> int:
    """Largest / most central tracked face; keeps the incumbent when still visible."""
    tracked = [f for f in faces if f.track >= 0]
    if current is not None and any(f.track == current for f in tracked):
        return current
    best = max(tracked, key=lambda f: (f.h - 0.5 * abs(f.cx - 0.5), -f.track))
    return best.track


def assign_active_speakers(
    samples: list[FrameSample],
    speech: Sequence[SpeechRegion] | None,
    params: SpeakerParams | None = None,
) -> int:
    """Set ``FrameSample.active_track`` in place. ``speech=None`` treats everything as speech.

    Returns the number of samples decided by the low-confidence fallback (no mouth data)."""
    p = params or SpeakerParams()
    half = max(p.half_window, p.min_window_samples * _median_dt(samples))
    activity = mouth_activity(samples, half)
    regions = sorted(speech, key=lambda r: r.start) if speech is not None else None
    ri = 0
    current: int | None = None
    since = -math.inf  # time of last switch
    quiet_since: float | None = None  # first time all visible faces were below min_activity
    challenger: tuple[int, float] | None = None  # (track, since) clearly beating the incumbent
    fallbacks = 0
    for s, acts in zip(samples, activity, strict=True):
        if regions is not None:
            while ri < len(regions) and regions[ri].end <= s.t:
                ri += 1
            in_speech = ri < len(regions) and regions[ri].start <= s.t
        else:
            in_speech = True
        tracked = [f for f in s.faces if f.track >= 0]
        contested = False
        if not in_speech or not tracked:
            s.active_track = None
            challenger = None
            if not tracked:
                current = None
            continue
        visible = {f.track for f in tracked}
        if len(visible) == 1:
            choice: int | None = next(iter(visible))
            quiet_since = None
        elif not acts:
            choice = _fallback_face(tracked, current)
            fallbacks += 1
            quiet_since = None
        else:
            best = max(sorted(acts), key=lambda k: acts[k])
            if acts[best] < p.min_activity:
                # Nobody visibly talking (off-screen voice?) -> drop after quiet_hold.
                if quiet_since is None:
                    quiet_since = s.t
                keep = current in visible and s.t - quiet_since < p.quiet_hold
                choice = current if keep else None
            else:
                quiet_since = None
                cur_act = acts.get(current, 0.0) if current in visible else None
                if cur_act is None:
                    choice = best
                elif best != current and acts[best] > cur_act * p.switch_ratio + p.switch_margin:
                    # The challenger must stay clearly ahead for ``challenge_s`` before taking
                    # over (and the incumbent must have held for ``min_hold``).
                    contested = True
                    if challenger is None or challenger[0] != best:
                        challenger = (best, s.t)
                    held = s.t - since >= p.min_hold
                    choice = best if held and s.t - challenger[1] >= p.challenge_s else current
                else:
                    choice = current
        if not contested or choice != current:
            challenger = None
        if choice != current:
            current = choice
            since = s.t
        s.active_track = current
    return fallbacks


def map_speakers_to_tracks(
    samples: list[FrameSample],
    turns: list[SpeakerTurn],
    *,
    min_samples: int = 4,
    min_purity: float = 0.6,
    min_confidence: float = 0.35,
) -> dict[str, tuple[int, float]]:
    """Diarization label -> (track id, confidence 0..1) by co-occurrence of ``active_track``
    with speaker turns. One-to-one; labels with weak or ambiguous evidence are omitted.

    confidence = purity (share of the label's active samples on that track) x exclusivity
    (share of the track's active samples that fall in that label's turns)."""
    if not turns:
        return {}
    ordered = sorted(turns, key=lambda tr: (tr.start, tr.end))
    starts = [tr.start for tr in ordered]
    max_len = max(tr.end - tr.start for tr in ordered)
    counts: dict[str, dict[int, int]] = {}
    label_total: dict[str, int] = {}
    track_total: dict[int, int] = {}
    for s in samples:
        if s.active_track is None:
            continue
        # Turns covering s.t start within [t - max_len, t]; overlapping turns all count.
        lo = bisect.bisect_left(starts, s.t - max_len)
        hi = bisect.bisect_right(starts, s.t)
        labels = {ordered[i].speaker for i in range(lo, hi) if ordered[i].end > s.t}
        for label in labels:
            row = counts.setdefault(label, {})
            row[s.active_track] = row.get(s.active_track, 0) + 1
            label_total[label] = label_total.get(label, 0) + 1
            track_total[s.active_track] = track_total.get(s.active_track, 0) + 1
    pairs = sorted(
        ((c, label, tid) for label, row in counts.items() for tid, c in row.items()),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    out: dict[str, tuple[int, float]] = {}
    used: set[int] = set()
    for c, label, tid in pairs:
        if label in out or tid in used or c < min_samples:
            continue
        purity = c / label_total[label]
        exclusivity = c / track_total[tid]
        conf = purity * exclusivity
        if purity < min_purity or conf < min_confidence:
            continue
        out[label] = (tid, round(conf, 3))
        used.add(tid)
    return out
