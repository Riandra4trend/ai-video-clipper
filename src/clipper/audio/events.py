"""Sparse audio events: YAMNet tagging (laughter, applause, cheering, music), energy/pitch
emphasis, and VAD silences."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clipper.assets import ensure_asset
from clipper.audio.wav import iter_blocks
from clipper.schemas.audio import AudioEvent, AudioEventLabel
from clipper.schemas.transcript import SpeechRegion

log = logging.getLogger(__name__)

YAMNET_ASSET = "yamnet.tflite"
YAMNET_RATE = 16000
YAMNET_WINDOW = 15600  # 0.975 s
YAMNET_WINDOW_S = YAMNET_WINDOW / YAMNET_RATE
YAMNET_CHUNK_WINDOWS = 64  # classify ~62 s per call; chunk edges stay on the window grid

# AudioSet display names (YAMNet class map) per event label.
LAUGHTER = frozenset(
    {"Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"}
)
APPLAUSE = frozenset({"Applause", "Clapping"})
CHEERING = frozenset({"Cheering", "Crowd"})
MUSIC = "Music"
# YAMNet indices 132..276 are "Music" followed by musical instruments, genres and moods;
# those sub-classes only count as music evidence when the model is confident about them.
MUSIC_FAMILY = range(132, 277)
MUSIC_SUBCLASS_MIN = 0.5


@dataclass(frozen=True)
class EventRule:
    threshold: float
    min_duration: float
    max_gap: float


EVENT_RULES: dict[AudioEventLabel, EventRule] = {
    "laughter": EventRule(threshold=0.25, min_duration=0.9, max_gap=YAMNET_WINDOW_S),
    "applause": EventRule(threshold=0.3, min_duration=0.9, max_gap=YAMNET_WINDOW_S),
    "cheering": EventRule(threshold=0.3, min_duration=0.9, max_gap=YAMNET_WINDOW_S),
    "music": EventRule(threshold=0.35, min_duration=2.9, max_gap=YAMNET_WINDOW_S),
}


@dataclass(frozen=True)
class Category:
    index: int
    name: str
    score: float


def window_label_scores(categories: Iterable[Category]) -> dict[AudioEventLabel, float]:
    """Collapse one YAMNet window's class scores into our event labels (max per label)."""
    out: dict[AudioEventLabel, float] = {}

    def bump(label: AudioEventLabel, score: float) -> None:
        out[label] = max(out.get(label, 0.0), score)

    for cat in categories:
        if cat.name in LAUGHTER:
            bump("laughter", cat.score)
        elif cat.name in APPLAUSE:
            bump("applause", cat.score)
        elif cat.name in CHEERING:
            bump("cheering", cat.score)
        elif cat.name == MUSIC or (cat.index in MUSIC_FAMILY and cat.score >= MUSIC_SUBCLASS_MIN):
            bump("music", cat.score)
    return out


def merge_windows(
    starts: Sequence[float],
    scores: Sequence[float],
    window_s: float,
    rule: EventRule,
) -> list[tuple[float, float, float]]:
    """Threshold per-window scores and merge active windows into ``(start, end, peak)`` events.

    Windows are merged when the gap between one active window's end and the next one's start
    is at most ``rule.max_gap``; events shorter than ``rule.min_duration`` are discarded.
    """
    events: list[tuple[float, float, float]] = []
    cur: list[float] | None = None
    for start, score in zip(starts, scores, strict=True):
        if score < rule.threshold:
            continue
        end = start + window_s
        if cur is not None and start - cur[1] <= rule.max_gap + 1e-9:
            cur[1] = max(cur[1], end)
            cur[2] = max(cur[2], score)
            continue
        if cur is not None:
            events.append((cur[0], cur[1], cur[2]))
        cur = [start, end, score]
    if cur is not None:
        events.append((cur[0], cur[1], cur[2]))
    return [e for e in events if e[1] - e[0] >= rule.min_duration - 1e-9]


def yamnet_scores(
    wav: Path, models_dir: Path
) -> tuple[list[float], dict[AudioEventLabel, list[float]]]:
    """Window start times and per-label scores from MediaPipe's YAMNet AudioClassifier."""
    from mediapipe.tasks.python.audio import audio_classifier
    from mediapipe.tasks.python.components.containers import audio_data
    from mediapipe.tasks.python.core import base_options

    model = ensure_asset(models_dir, YAMNET_ASSET)
    options = audio_classifier.AudioClassifierOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(model)),
        running_mode=_clips_mode(),
        max_results=-1,
        score_threshold=0.05,
    )
    starts: list[float] = []
    scores: dict[AudioEventLabel, list[float]] = {label: [] for label in EVENT_RULES}
    offset = 0.0
    with audio_classifier.AudioClassifier.create_from_options(options) as classifier:
        for block in iter_blocks(wav, YAMNET_WINDOW * YAMNET_CHUNK_WINDOWS):
            data = audio_data.AudioData.create_from_array(block.astype(np.float32), YAMNET_RATE)
            for result in classifier.classify(data):
                if not result.classifications:
                    continue
                cats = [
                    Category(c.index, c.category_name or "", float(c.score))
                    for c in result.classifications[0].categories
                ]
                per_label = window_label_scores(cats)
                starts.append(round(offset + result.timestamp_ms / 1000.0, 3))
                for label in EVENT_RULES:
                    scores[label].append(per_label.get(label, 0.0))
            offset += len(block) / YAMNET_RATE
    return starts, scores


def _clips_mode() -> object:
    from mediapipe.tasks.python.audio.core.audio_task_running_mode import AudioTaskRunningMode

    return AudioTaskRunningMode.AUDIO_CLIPS


def yamnet_events(wav: Path, models_dir: Path, duration: float) -> list[AudioEvent]:
    starts, scores = yamnet_scores(wav, models_dir)
    events: list[AudioEvent] = []
    for label, rule in EVENT_RULES.items():
        for s, e, peak in merge_windows(starts, scores[label], YAMNET_WINDOW_S, rule):
            events.append(
                AudioEvent(
                    start=round(s, 3),
                    end=round(min(e, duration), 3),
                    label=label,
                    score=round(min(1.0, peak), 4),
                    source="yamnet",
                )
            )
    return events


# ------------------------------------------------------------------ energy / prosody


RMS_STD_FLOOR_DB = 2.0
PITCH_STD_FLOOR_ST = 1.5
BASELINE_S = 10.0
BASELINE_EXCLUDE_S = 1.0  # the bin's own +-1 s is left out of its baseline
MIN_BASELINE_S = 2.0
MIN_EMPHASIS_S = 0.3
SMOOTH_S = 0.3
ACTIVE_FLOOR_DB = -55.0
ACTIVE_BELOW_MEDIAN_DB = 25.0


def _moving_mean(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) == 0:
        return x.astype(np.float64)
    return np.convolve(x, np.ones(k) / k, mode="same")


def _rolling_stats(
    x: np.ndarray, mask: np.ndarray, win: int, exclude: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rolling mean/std/count of ``x`` over masked bins in a centred window of ``win`` bins,
    leaving out the ``exclude`` bins on each side of the centre (O(n) via cumulative sums)."""
    m = mask.astype(np.float64)
    xv = np.where(mask, x, 0.0)
    c1 = np.concatenate([[0.0], np.cumsum(xv)])
    c2 = np.concatenate([[0.0], np.cumsum(xv * xv)])
    cn = np.concatenate([[0.0], np.cumsum(m)])
    n_all = len(x)
    idx = np.arange(n_all)

    def span(lo_off: int, hi_off: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo = np.clip(idx - lo_off, 0, n_all)
        hi = np.clip(idx + hi_off + 1, 0, n_all)
        return c1[hi] - c1[lo], c2[hi] - c2[lo], cn[hi] - cn[lo]

    s1, s2, n = span(win // 2, win // 2)
    if exclude > 0:
        e1, e2, en = span(exclude, exclude)
        s1, s2, n = s1 - e1, s2 - e2, n - en
    safe = np.maximum(n, 1.0)
    mean = s1 / safe
    var = np.maximum(s2 / safe - mean * mean, 0.0)
    return mean, np.sqrt(var), n


def _median3(x: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return x
    padded = np.pad(x, 1, mode="edge")
    stacked = np.stack([padded[:-2], padded[1:-1], padded[2:]])
    return np.asarray(np.median(stacked, axis=0))


def emphasis_z(
    rms_db: np.ndarray, pitch_hz: np.ndarray, speech: np.ndarray, hop_s: float
) -> np.ndarray:
    """Per-bin emphasis z-score: max of loudness and pitch deviation from a rolling baseline
    of the surrounding ~10 s of active speech (0 outside active speech).

    Loudness is smoothed over ~0.3 s in the energy domain; pauses inside VAD regions (far
    below the speech level) are excluded so they do not inflate the baseline spread.
    """
    n = len(rms_db)
    if n == 0 or not speech.any():
        return np.zeros(n)
    win = max(3, round(BASELINE_S / hop_s))
    excl = round(BASELINE_EXCLUDE_S / hop_s)
    min_count = MIN_BASELINE_S / hop_s
    energy = np.power(10.0, rms_db.astype(np.float64) / 10.0)
    loud = 10.0 * np.log10(np.maximum(_moving_mean(energy, round(SMOOTH_S / hop_s)), 1e-12))
    level = float(np.median(rms_db[speech]))
    active = speech & (rms_db > ACTIVE_FLOOR_DB) & (rms_db > level - ACTIVE_BELOW_MEDIAN_DB)
    mean, std, cnt = _rolling_stats(loud, active, win, excl)
    z_rms = np.where(
        active & (cnt >= min_count), (loud - mean) / np.maximum(std, RMS_STD_FLOOR_DB), 0.0
    )

    z_pitch = np.zeros(n)
    if len(pitch_hz) == n:
        voiced = active & (pitch_hz > 0)
        st = np.where(voiced, 12.0 * np.log2(np.maximum(pitch_hz, 1.0) / 100.0), 0.0)
        st = np.where(voiced, _median3(st), 0.0)
        p_mean, p_std, p_cnt = _rolling_stats(st, voiced, win, excl)
        z_pitch = np.where(
            voiced & (p_cnt >= min_count / 2),
            (st - p_mean) / np.maximum(p_std, PITCH_STD_FLOOR_ST),
            0.0,
        )
    return np.maximum(z_rms, z_pitch)


def emphasis_events(
    rms_db: np.ndarray,
    pitch_hz: np.ndarray,
    speech: np.ndarray,
    hop_s: float,
    z_threshold: float,
) -> list[AudioEvent]:
    z = emphasis_z(rms_db, pitch_hz, speech, hop_s)
    active = z >= z_threshold
    min_bins = max(1, round(MIN_EMPHASIS_S / hop_s))
    events: list[AudioEvent] = []
    for a, b in _runs(active, max_gap=max(1, round(0.2 / hop_s))):
        if b - a < min_bins:
            continue
        peak = float(z[a:b].max())
        events.append(
            AudioEvent(
                start=round(a * hop_s, 3),
                end=round(b * hop_s, 3),
                label="emphasis",
                score=round(min(1.0, peak / (2.0 * z_threshold)), 4),
                source="energy",
            )
        )
    return events


def _runs(active: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Half-open index runs of true values; runs separated by <= ``max_gap`` false bins merge."""
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]]) + 1
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def silence_events(
    regions: Sequence[SpeechRegion], duration: float, min_gap: float = 1.0
) -> list[AudioEvent]:
    """Gaps between VAD speech regions (including leading/trailing) of at least ``min_gap``."""
    events: list[AudioEvent] = []
    prev = 0.0
    bounds = [(r.start, r.end) for r in regions] + [(duration, duration)]
    for start, end in bounds:
        if start - prev >= min_gap:
            gap = start - prev
            events.append(
                AudioEvent(
                    start=round(prev, 3),
                    end=round(start, 3),
                    label="silence",
                    score=round(min(1.0, gap / 5.0), 4),
                    source="vad",
                )
            )
        prev = max(prev, end)
    return events


def count_labels(events: Iterable[AudioEvent]) -> Mapping[str, int]:
    counts: dict[str, int] = {}
    for e in events:
        counts[e.label] = counts.get(e.label, 0) + 1
    return counts
