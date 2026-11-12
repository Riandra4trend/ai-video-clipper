"""Speech recognition with faster-whisper (CTranslate2) and word-level timestamps.

Long sources are transcribed in ~10 minute windows cut at the quietest point near each window
end, so memory (features, VAD buffers) stays bounded on multi-hour files. Language is detected
once (first window with speech) and then fixed for the remaining windows.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from clipper.asr.gpu import prepare_cuda
from clipper.audio.wav import read_span, require_rate, wav_info
from clipper.config import AsrConfig, VadConfig
from clipper.errors import ClipperError, ConfigError, MediaError, ModelDownloadError
from clipper.media.ingest import audio_path
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.transcript import AsrSegment, Transcript, Word
from clipper.storage.io import write_model

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

log = logging.getLogger(__name__)

TRANSCRIPT_FILE = "transcript.json"
SAMPLE_RATE = 16000
CHUNK_S = 600.0  # nominal transcription window
CUT_SEARCH_S = 45.0  # the cut is placed at the quietest point of the window's last N seconds
CUT_SMOOTH_S = 0.4
# People do repeat short phrases ("There you go. There you go."); decoder loops repeat whole
# sentences. A repeated segment of >= REPEAT_MIN_WORDS words is a loop on its 2nd occurrence;
# shorter ones only from the (REPEAT_MAX_RUN + 1)-th consecutive occurrence on.
REPEAT_MIN_WORDS = 5
REPEAT_MAX_RUN = 2


# ------------------------------------------------------------------ model resolution


@dataclass(frozen=True)
class ResolvedAsr:
    model: str
    device: str
    compute_type: str


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if prepare_cuda() else "cpu"
    if device == "cuda" and not prepare_cuda():
        raise ConfigError(
            "asr.device is 'cuda' but CTranslate2 sees no CUDA device; install the NVIDIA driver "
            "and the gpu extra (nvidia-cublas-cu12, nvidia-cudnn-cu12) or set asr.device: cpu"
        )
    return device


def resolve_asr(model: str, device: str, compute_type: str = "auto") -> ResolvedAsr:
    dev = resolve_device(device)
    cuda = dev == "cuda"
    return ResolvedAsr(
        model=("large-v3-turbo" if cuda else "small") if model == "auto" else model,
        device=dev,
        compute_type=("float16" if cuda else "int8") if compute_type == "auto" else compute_type,
    )


_models: dict[tuple[str, str, str, int, str], WhisperModel] = {}
_models_lock = threading.Lock()


def load_model(spec: ResolvedAsr, models_dir: Path, cpu_threads: int = 0) -> WhisperModel:
    """Load (once per process) a faster-whisper model into ``models_dir/whisper``."""
    root = models_dir / "whisper"
    key = (spec.model, spec.device, spec.compute_type, cpu_threads, str(root))
    with _models_lock:
        if key in _models:
            return _models[key]
        from faster_whisper import WhisperModel

        root.mkdir(parents=True, exist_ok=True)
        log.info("loading whisper %s on %s (%s)", spec.model, spec.device, spec.compute_type)
        try:
            model = WhisperModel(
                spec.model,
                device=spec.device,
                compute_type=spec.compute_type,
                cpu_threads=cpu_threads,
                download_root=str(root),
            )
        except RuntimeError as exc:
            raise ClipperError(
                f"cannot initialise whisper {spec.model!r} on {spec.device} "
                f"({spec.compute_type}): {exc}. Set asr.device: cpu or asr.compute_type to a "
                "type the device supports"
            ) from exc
        except (OSError, ValueError) as exc:
            raise ModelDownloadError(
                f"cannot load whisper model {spec.model!r} into {root}: {exc}"
            ) from exc
        _models[key] = model
        return model


def build_prompt(cfg: AsrConfig) -> str | None:
    parts = [cfg.initial_prompt.strip() if cfg.initial_prompt else ""]
    vocab = [v.strip() for v in cfg.vocabulary if v.strip()]
    if vocab:
        parts.append(", ".join(vocab) + ".")
    prompt = " ".join(p for p in parts if p)
    return prompt or None


def vad_parameters(cfg: VadConfig) -> dict[str, Any]:
    return {
        "threshold": cfg.threshold,
        "min_speech_duration_ms": cfg.min_speech_ms,
        "min_silence_duration_ms": cfg.min_silence_ms,
        "speech_pad_ms": cfg.speech_pad_ms,
    }


# ------------------------------------------------------------------ hallucination guards


@dataclass
class RawWord:
    start: float
    end: float
    text: str
    prob: float


@dataclass
class RawSegment:
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    temperature: float | None = None
    words: list[RawWord] = field(default_factory=list)


_NON_WORD = re.compile(r"[^\w\s']+")


def _norm(text: str) -> str:
    return " ".join(_NON_WORD.sub(" ", text.lower()).split())


def hallucination_reasons(segments: Sequence[RawSegment], cfg: AsrConfig) -> list[str | None]:
    """Why each segment is a likely hallucination (``None`` = keep).

    - ``silence``: low confidence decoding over audio Whisper itself thinks is non-speech;
    - ``compression``: highly repetitive text (gzip ratio above the limit);
    - ``repeat``: the segment repeats the previous segment(s) verbatim (decoder loop);
    - ``empty``: no text at all.
    """
    reasons: list[str | None] = []
    prev = ""
    run = 0
    for seg in segments:
        norm = _norm(seg.text)
        run = run + 1 if norm and norm == prev else 1
        prev = norm
        reason: str | None = None
        if not norm:
            reason = "empty"
        elif seg.avg_logprob < cfg.drop_logprob_below and (
            seg.no_speech_prob > cfg.drop_no_speech_above
        ):
            reason = "silence"
        elif seg.compression_ratio > cfg.drop_compression_above:
            reason = "compression"
        elif run >= 2 and (len(norm.split()) >= REPEAT_MIN_WORDS or run > REPEAT_MAX_RUN):
            reason = "repeat"
        reasons.append(reason)
    return reasons


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def build_transcript_items(
    segments: Sequence[RawSegment], reasons: Sequence[str | None], duration: float
) -> tuple[list[AsrSegment], list[Word]]:
    """Assign global word indices, enforce monotonic non-overlapping in-range word times."""
    out_segments: list[AsrSegment] = []
    words: list[Word] = []
    prev_end = 0.0
    for idx, (seg, reason) in enumerate(zip(segments, reasons, strict=True)):
        first = len(words)
        if reason is None:
            for w in seg.words:
                text = w.text.strip()
                if not text:
                    continue
                start = max(_clamp(w.start, 0.0, duration), prev_end)
                end = max(_clamp(w.end, 0.0, duration), start)
                words.append(
                    Word(
                        i=len(words),
                        text=text,
                        start=round(start, 3),
                        end=round(end, 3),
                        prob=round(_clamp(w.prob, 0.0, 1.0), 4),
                    )
                )
                prev_end = words[-1].end
        start = _clamp(seg.start, 0.0, duration)
        out_segments.append(
            AsrSegment(
                id=idx,
                start=round(start, 3),
                end=round(max(_clamp(seg.end, 0.0, duration), start), 3),
                text=seg.text.strip(),
                word_start=first,
                word_end=len(words),
                avg_logprob=round(seg.avg_logprob, 4),
                no_speech_prob=round(seg.no_speech_prob, 4),
                compression_ratio=round(seg.compression_ratio, 4),
                temperature=seg.temperature,
                dropped=reason is not None,
            )
        )
    return out_segments, words


# ------------------------------------------------------------------ windowing


def quietest_cut(audio: np.ndarray, search_from: int, sr: int = SAMPLE_RATE) -> int:
    """Sample index of the centre of the quietest ``CUT_SMOOTH_S`` stretch after ``search_from``."""
    frame = sr // 50
    region = audio[search_from:]
    n = len(region) // frame
    if n < 2:
        return len(audio)
    energy = np.square(region[: n * frame].reshape(n, frame).astype(np.float64)).mean(axis=1)
    k = max(1, round(CUT_SMOOTH_S * sr / frame))
    smooth = np.convolve(energy, np.ones(k) / k, mode="same") if n >= k else energy
    return search_from + int(np.argmin(smooth)) * frame + frame // 2


def iter_windows(wav: Path, total: int, sr: int = SAMPLE_RATE) -> Iterable[tuple[int, np.ndarray]]:
    """Yield ``(offset_samples, audio)`` windows covering ``[0, total)`` without gaps."""
    chunk = int(CHUNK_S * sr)
    search = int(CUT_SEARCH_S * sr)
    pos = 0
    while pos < total:
        remaining = total - pos
        if remaining <= chunk + search:
            yield pos, read_span(wav, pos, remaining)
            return
        audio = read_span(wav, pos, chunk)
        cut = quietest_cut(audio, chunk - search, sr)
        yield pos, audio[:cut]
        pos += cut


# ------------------------------------------------------------------ transcription


@dataclass
class _Decoded:
    segments: list[RawSegment]
    language: str
    language_probability: float


def _decode(
    model: WhisperModel,
    wav: Path,
    total: int,
    cfg: AsrConfig,
    vad: VadConfig,
) -> _Decoded:
    prompt = build_prompt(cfg)
    language = cfg.language
    language_probability = 1.0 if language else 0.0
    segments: list[RawSegment] = []
    duration = total / SAMPLE_RATE
    t0 = time.perf_counter()
    next_log = 60.0
    for offset, audio in iter_windows(wav, total):
        off_s = offset / SAMPLE_RATE
        seg_iter, info = model.transcribe(
            audio,
            language=language,
            beam_size=cfg.beam_size,
            word_timestamps=True,
            vad_filter=cfg.vad_filter,
            vad_parameters=vad_parameters(vad) if cfg.vad_filter else None,
            condition_on_previous_text=cfg.condition_on_previous_text,
            initial_prompt=prompt,
        )
        found = 0
        for s in seg_iter:
            found += 1
            segments.append(
                RawSegment(
                    start=s.start + off_s,
                    end=s.end + off_s,
                    text=s.text,
                    avg_logprob=float(s.avg_logprob),
                    no_speech_prob=float(s.no_speech_prob),
                    compression_ratio=float(s.compression_ratio),
                    temperature=None if s.temperature is None else float(s.temperature),
                    words=[
                        RawWord(w.start + off_s, w.end + off_s, w.word, float(w.probability))
                        for w in (s.words or [])
                    ],
                )
            )
            if s.end + off_s >= next_log:
                elapsed = time.perf_counter() - t0
                log.info(
                    "transcribe: %.1f / %.1f min (%.1fx realtime)",
                    (s.end + off_s) / 60,
                    duration / 60,
                    (s.end + off_s) / max(elapsed, 1e-6),
                )
                next_log = s.end + off_s + 60.0
        if language is None and found:
            language = info.language
            language_probability = float(info.language_probability)
            log.info("transcribe: language %s (p=%.2f)", language, language_probability)
    return _Decoded(
        segments=segments,
        language=language or "unknown",
        language_probability=language_probability,
    )


def transcribe_wav(
    wav: Path, cfg: AsrConfig, vad: VadConfig, models_dir: Path
) -> tuple[Transcript, dict[str, Any]]:
    info = wav_info(wav)
    require_rate(info, SAMPLE_RATE, "Whisper")
    spec = resolve_asr(cfg.model, cfg.device, cfg.compute_type)
    model = load_model(spec, models_dir, cfg.cpu_threads)
    t0 = time.perf_counter()
    try:
        decoded = _decode(model, wav, info.frames, cfg, vad)
    except RuntimeError as exc:
        raise ClipperError(
            f"whisper decoding failed on {spec.device} ({spec.compute_type}): {exc}. "
            "If this is a CUDA/cuDNN error, set asr.device: cpu"
        ) from exc
    elapsed = time.perf_counter() - t0
    reasons = hallucination_reasons(decoded.segments, cfg)
    segments, words = build_transcript_items(decoded.segments, reasons, info.duration)
    dropped_words = sum(
        len(seg.words) for seg, r in zip(decoded.segments, reasons, strict=True) if r
    )
    reason_counts: dict[str, int] = {}
    for r in reasons:
        if r:
            reason_counts[r] = reason_counts.get(r, 0) + 1
    transcript = Transcript(
        backend="faster-whisper",
        model=spec.model,
        device=spec.device,
        compute_type=spec.compute_type,
        language=decoded.language,
        language_probability=round(decoded.language_probability, 4),
        duration=round(info.duration, 3),
        alignment="whisper-dtw",
        options={
            "beam_size": cfg.beam_size,
            "language_requested": cfg.language,
            "vad_filter": cfg.vad_filter,
            "vad": vad_parameters(vad) if cfg.vad_filter else None,
            "condition_on_previous_text": cfg.condition_on_previous_text,
            "initial_prompt": build_prompt(cfg),
            "window_s": CHUNK_S,
            "dropped": reason_counts,
        },
        segments=segments,
        words=words,
    )
    metrics = {
        "model": spec.model,
        "device": spec.device,
        "compute_type": spec.compute_type,
        "language": decoded.language,
        "segments": len(segments),
        "words": len(words),
        "dropped_segments": sum(reason_counts.values()),
        "dropped_words": dropped_words,
        "decode_s": round(elapsed, 2),
        "realtime_factor": round(info.duration / elapsed, 2) if elapsed > 0 else None,
    }
    return transcript, metrics


def decode_16k_mono(path: Path) -> np.ndarray:
    """First audio stream of any media file as 16 kHz mono float32.

    faster-whisper's own ``decode_audio`` passes ``metadata_errors`` to ``av.open``, which
    PyAV >= 16 no longer accepts, so short media are decoded here instead.
    """
    import av

    chunks: list[np.ndarray] = []
    try:
        with av.open(str(path), mode="r") as container:
            if not container.streams.audio:
                raise MediaError(f"{path} has no audio stream")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
    except av.FFmpegError as exc:
        raise MediaError(f"cannot decode audio of {path}: {exc}") from exc
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def quick_transcribe(
    audio_path: Path,
    *,
    model: str,
    models_dir: Path,
    language: str | None,
    device: str = "auto",
) -> str:
    """Plain transcript text of a short audio/video file (e.g. a rendered clip)."""
    spec = resolve_asr(model, device)
    whisper = load_model(spec, models_dir)
    audio = decode_16k_mono(audio_path)
    if len(audio) == 0:
        return ""
    try:
        segments, _ = whisper.transcribe(
            audio,
            language=language,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(t for s in segments if (t := s.text.strip()))
    except RuntimeError as exc:
        raise ClipperError(f"whisper failed on {audio_path}: {exc}") from exc


class TranscribeStage(Stage):
    name = "transcribe"
    version = "1"
    scope = "source"
    deps = ("ingest",)
    description = "faster-whisper transcription with word timestamps"

    def config_slice(self, ctx: RunContext) -> Any:
        asr = ctx.cfg.asr
        spec = resolve_asr(asr.model, asr.device, asr.compute_type)
        return {
            "model": spec.model,
            "device": spec.device,
            "compute_type": spec.compute_type,
            "language": asr.language,
            "beam_size": asr.beam_size,
            "vad_filter": asr.vad_filter,
            "vad": vad_parameters(ctx.cfg.vad) if asr.vad_filter else None,
            "condition_on_previous_text": asr.condition_on_previous_text,
            "initial_prompt": build_prompt(asr),
            "guards": [
                asr.drop_logprob_below,
                asr.drop_no_speech_above,
                asr.drop_compression_above,
                REPEAT_MIN_WORDS,
                REPEAT_MAX_RUN,
            ],
            "window_s": [CHUNK_S, CUT_SEARCH_S],
            "faster_whisper": version("faster-whisper"),
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        transcript, metrics = transcribe_wav(
            audio_path(inputs["ingest"]), ctx.cfg.asr, ctx.cfg.vad, ctx.cfg.models_dir
        )
        write_model(out_dir / TRANSCRIPT_FILE, transcript)
        return metrics
