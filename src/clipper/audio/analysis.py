"""Audio evidence stage: per-hop loudness / onset / pitch / speech-rate curves plus events.

The analysis WAV is streamed in ~60 s blocks aligned to the hop grid, so multi-hour sources
need only O(hops) memory. Pitch (YIN) runs only on bins inside VAD speech.
"""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from clipper.asr.transcribe import TRANSCRIPT_FILE
from clipper.asr.vad import VAD_FILE
from clipper.audio.events import (
    count_labels,
    emphasis_events,
    silence_events,
    yamnet_events,
)
from clipper.audio.wav import iter_blocks, wav_info
from clipper.config import AudioConfig
from clipper.media.ingest import audio_path
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.audio import AudioAnalysis, AudioEvent
from clipper.schemas.transcript import SpeechRegion, Transcript, VadResult, Word
from clipper.smart_app_control import refusal_note
from clipper.storage.io import write_model

log = logging.getLogger(__name__)

ANALYSIS_FILE = "audio_analysis.json"
BLOCK_S = 60.0
DB_FLOOR = -100.0
ONSET_SUBHOPS = 5  # onset envelope frames per hop (max-pooled)
PITCH_FMIN = 65.0
PITCH_FMAX = 400.0
PITCH_FRAME = 1024  # 64 ms at 16 kHz
VOICED_MIN_DB = -50.0
VOICED_MAX_ZCR = 0.2
RATE_WINDOW_S = 3.0


def speech_mask(regions: Sequence[SpeechRegion], n_bins: int, hop_s: float) -> np.ndarray:
    """True for bins whose centre lies inside a speech region."""
    mask = np.zeros(n_bins, dtype=bool)
    for r in regions:
        a = max(0, int(np.ceil(r.start / hop_s - 0.5)))
        b = min(n_bins, int(np.ceil(r.end / hop_s - 0.5)))
        if b > a:
            mask[a:b] = True
    return mask


def speech_rate(words: Sequence[Word], n_bins: int, hop_s: float) -> np.ndarray:
    """Words per second whose midpoint falls in a ``RATE_WINDOW_S`` window centred per bin."""
    if n_bins == 0:
        return np.zeros(0)
    counts = np.zeros(n_bins + 1)
    for w in words:
        k = int(((w.start + w.end) / 2) / hop_s)
        if 0 <= k < n_bins:
            counts[k + 1] += 1
    cum = np.cumsum(counts)
    half = max(1, round(RATE_WINDOW_S / hop_s / 2))
    idx = np.arange(n_bins)
    lo = np.clip(idx - half, 0, n_bins)
    hi = np.clip(idx + half + 1, 0, n_bins)
    return (cum[hi] - cum[lo]) / ((hi - lo) * hop_s)


def _yin(signal: np.ndarray, sr: int, hop: int) -> np.ndarray:
    import librosa

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(
            librosa.yin(
                signal,
                fmin=PITCH_FMIN,
                fmax=PITCH_FMAX,
                sr=sr,
                frame_length=PITCH_FRAME,
                hop_length=hop,
                center=False,
            )
        )


def _block_pitch(
    x: np.ndarray, mask: np.ndarray, rms_db: np.ndarray, zcr: np.ndarray, sr: int, hop: int
) -> np.ndarray:
    """F0 per bin (frame centred on the bin centre) for speech bins; 0 when unvoiced."""
    out = np.zeros(len(mask))
    lead = hop // 2 - PITCH_FRAME // 2
    if lead < 0:
        x = np.pad(x, (-lead, PITCH_FRAME))
        base = 0
    else:
        x = np.pad(x, (0, PITCH_FRAME))
        base = lead
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return out
    breaks = np.flatnonzero(np.diff(idx) > 1)
    for a, b in zip(
        np.concatenate([[idx[0]], idx[breaks + 1]]),
        np.concatenate([idx[breaks], [idx[-1]]]) + 1,
        strict=True,
    ):
        seg = x[base + a * hop : base + (b - 1) * hop + PITCH_FRAME]
        f0 = _yin(seg, sr, hop)[: b - a]
        out[a : a + len(f0)] = f0
    voiced = (
        mask
        & (rms_db > VOICED_MIN_DB)
        & (zcr < VOICED_MAX_ZCR)
        & (out > PITCH_FMIN * 1.01)
        & (out < PITCH_FMAX * 0.99)
    )
    return np.where(voiced, out, 0.0)


def _onset(x: np.ndarray, context: np.ndarray, sr: int, hop: int, n_bins: int) -> np.ndarray:
    import librosa

    sub = max(1, hop // ONSET_SUBHOPS)
    y = np.concatenate([context, x])
    env = np.asarray(librosa.onset.onset_strength(y=y, sr=sr, hop_length=sub, n_fft=1024))
    times = np.arange(len(env)) * sub - len(context)
    keep = (times >= 0) & (times < n_bins * hop)
    bins = (times[keep] // hop).astype(np.int64)
    out = np.zeros(n_bins)
    np.maximum.at(out, bins, env[keep])
    return out


def analyze_curves(
    wav: Path, regions: Sequence[SpeechRegion], hop_s: float, pitch: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream the WAV and return ``(rms_db, onset_raw, pitch_hz)`` per hop."""
    info = wav_info(wav)
    sr = info.sample_rate
    hop = max(1, round(hop_s * sr))
    n_bins = int(np.ceil(info.frames / hop))
    mask = speech_mask(regions, n_bins, hop / sr)
    rms_db = np.full(n_bins, DB_FLOOR)
    onset = np.zeros(n_bins)
    f0 = np.zeros(n_bins)
    block_bins = max(1, round(BLOCK_S / (hop / sr)))
    context = np.zeros(sr // 2, dtype=np.float32)
    k0 = 0
    for block in iter_blocks(wav, block_bins * hop):
        nb = int(np.ceil(len(block) / hop))
        x = np.pad(block, (0, nb * hop - len(block)))
        frames = x.reshape(nb, hop).astype(np.float64)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        rms_db[k0 : k0 + nb] = np.maximum(20.0 * np.log10(np.maximum(rms, 1e-12)), DB_FLOOR)
        onset[k0 : k0 + nb] = _onset(x, context, sr, hop, nb)
        if pitch:
            signs = np.signbit(frames)
            zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
            f0[k0 : k0 + nb] = _block_pitch(
                x, mask[k0 : k0 + nb], rms_db[k0 : k0 + nb], zcr, sr, hop
            )
        context = x[-len(context) :].copy()
        k0 += nb
    return rms_db, onset, f0


def normalize_onset(onset: np.ndarray) -> np.ndarray:
    """Scale to 0..1 by the 99th percentile (robust to isolated transients)."""
    if len(onset) == 0:
        return onset
    ref = float(np.percentile(onset, 99))
    if ref <= 0:
        return np.zeros_like(onset)
    return np.clip(onset / ref, 0.0, 1.0)


def analyze_audio(
    wav: Path,
    vad: VadResult,
    transcript: Transcript,
    cfg: AudioConfig,
    models_dir: Path,
) -> AudioAnalysis:
    info = wav_info(wav)
    hop_s = cfg.hop_s
    t0 = time.perf_counter()
    rms_db, onset, f0 = analyze_curves(wav, vad.regions, hop_s, cfg.pitch)
    hop_eff = max(1, round(hop_s * info.sample_rate)) / info.sample_rate
    mask = speech_mask(vad.regions, len(rms_db), hop_eff)
    rate = speech_rate(transcript.words, len(rms_db), hop_eff)
    log.info("audio: curves for %.1f min in %.1fs", info.duration / 60, time.perf_counter() - t0)

    speech_db = rms_db[mask] if mask.any() else rms_db
    notes: list[str] = []
    if not mask.any():
        notes.append("no VAD speech: loudness statistics computed over the whole file")
    loud_mean = float(np.mean(speech_db)) if len(speech_db) else DB_FLOOR
    loud_p95 = float(np.percentile(speech_db, 95)) if len(speech_db) else DB_FLOOR

    events: list[AudioEvent] = []
    events += emphasis_events(
        rms_db, f0 if cfg.pitch else np.zeros(0), mask, hop_eff, cfg.emphasis_z
    )
    events += silence_events(vad.regions, info.duration)
    detector = "energy-only"
    if cfg.events == "yamnet":
        t1 = time.perf_counter()
        try:
            events += yamnet_events(wav, models_dir, info.duration)
            detector = "yamnet"
            log.info("audio: yamnet tagging in %.1fs", time.perf_counter() - t1)
        except Exception as exc:  # MediaPipe audio tasks are not available on every platform
            note = refusal_note(exc, "mediapipe")
            log.warning("YAMNet audio tagging unavailable: %s%s", exc, note)
            notes.append(f"YAMNet audio tagging failed ({type(exc).__name__}: {exc}){note}")
    else:
        notes.append("audio event tagging disabled (audio.events: none)")
    events.sort(key=lambda e: (e.start, e.label))

    return AudioAnalysis(
        hop_s=hop_eff,
        rms_db=[round(float(v), 1) for v in rms_db],
        onset=[round(float(v), 3) for v in normalize_onset(onset)],
        pitch_hz=[round(float(v), 1) for v in f0] if cfg.pitch else [],
        speech_rate=[round(float(v), 2) for v in rate],
        loudness_mean_db=round(loud_mean, 2),
        loudness_p95_db=round(loud_p95, 2),
        events=events,
        event_detector=detector,
        notes=notes,
    )


class AudioStage(Stage):
    name = "audio"
    version = "1"
    scope = "source"
    deps = ("ingest", "vad", "transcribe")
    description = "loudness, prosody and audio events"

    def config_slice(self, ctx: RunContext) -> Any:
        a = ctx.cfg.audio
        return {
            "audio": a,
            "librosa": version("librosa"),
            "mediapipe": version("mediapipe") if a.events == "yamnet" else None,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        result = analyze_audio(
            audio_path(inputs["ingest"]),
            inputs["vad"].load(VAD_FILE, VadResult),
            inputs["transcribe"].load(TRANSCRIPT_FILE, Transcript),
            ctx.cfg.audio,
            ctx.cfg.models_dir,
        )
        write_model(out_dir / ANALYSIS_FILE, result)
        return {
            "bins": len(result.rms_db),
            "event_detector": result.event_detector,
            "events": dict(count_labels(result.events)),
            "loudness_mean_db": result.loudness_mean_db,
        }
