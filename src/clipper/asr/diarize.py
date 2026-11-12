"""Speaker diarization (sherpa-onnx by default, pyannote.audio optionally).

Raw backend turns are post-processed identically for every backend: clipped to VAD speech,
adjacent same-speaker turns merged, labels renamed ``SPEAKER_00..`` by first appearance.
Labels are unsupervised clusters: consumers must treat them as uncertain.
"""

from __future__ import annotations

import bisect
import logging
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from clipper.asr.vad import VAD_FILE
from clipper.assets import ensure_asset
from clipper.audio.wav import read_span, require_rate, wav_info
from clipper.config import DiarizationConfig
from clipper.errors import ConfigError
from clipper.media.ingest import audio_path
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.transcript import Diarization, SpeakerTurn, SpeechRegion, VadResult
from clipper.storage.io import write_model

log = logging.getLogger(__name__)

DIARIZATION_FILE = "diarization.json"
SAMPLE_RATE = 16000
MERGE_GAP_S = 0.3
MIN_TURN_S = 0.1
UNVERIFIED_NOTE = (
    "speaker labels are unsupervised clusters (unverified): the same person may be split "
    "across labels or different people merged; confidence is unknown"
)

RawTurn = tuple[float, float, str]


# ------------------------------------------------------------------ post-processing


def clip_to_speech(turns: Iterable[RawTurn], speech: Sequence[SpeechRegion]) -> list[RawTurn]:
    """Intersect each turn with the (sorted, disjoint) speech regions."""
    ends = [r.end for r in speech]
    out: list[RawTurn] = []
    for start, end, spk in turns:
        k = bisect.bisect_right(ends, start)
        while k < len(speech) and speech[k].start < end:
            s, e = max(start, speech[k].start), min(end, speech[k].end)
            if e > s:
                out.append((s, e, spk))
            k += 1
    return out


def merge_adjacent(turns: Sequence[RawTurn], max_gap: float = MERGE_GAP_S) -> list[RawTurn]:
    """Merge consecutive (in time) turns of the same speaker separated by < ``max_gap``."""
    out: list[RawTurn] = []
    for start, end, spk in sorted(turns, key=lambda t: (t[0], t[1])):
        if out and out[-1][2] == spk and start - out[-1][1] < max_gap:
            prev = out[-1]
            out[-1] = (prev[0], max(prev[1], end), spk)
        else:
            out.append((start, end, spk))
    return out


def relabel(turns: Sequence[RawTurn]) -> list[SpeakerTurn]:
    names: dict[str, str] = {}
    out: list[SpeakerTurn] = []
    for start, end, spk in turns:
        if spk not in names:
            names[spk] = f"SPEAKER_{len(names):02d}"
        out.append(SpeakerTurn(start=round(start, 3), end=round(end, 3), speaker=names[spk]))
    return out


def overlap_ratio(turns: Sequence[SpeakerTurn]) -> float:
    """Fraction of the time covered by any turn that is covered by two or more turns."""
    events: list[tuple[float, int]] = []
    for t in turns:
        if t.end > t.start:
            events += [(t.start, 1), (t.end, -1)]
    events.sort()
    active = 0
    covered = overlapped = 0.0
    last = 0.0
    for pos, delta in events:
        if active >= 1:
            covered += pos - last
        if active >= 2:
            overlapped += pos - last
        active += delta
        last = pos
    return round(overlapped / covered, 4) if covered > 0 else 0.0


def postprocess(raw: Iterable[RawTurn], speech: Sequence[SpeechRegion] | None) -> list[SpeakerTurn]:
    turns = sorted(raw, key=lambda t: (t[0], t[1]))
    if speech is not None:
        turns = clip_to_speech(turns, speech)
    merged = [t for t in merge_adjacent(turns) if t[1] - t[0] >= MIN_TURN_S]
    return relabel(merged)


# ------------------------------------------------------------------ backends


def _read_audio(wav: Path) -> np.ndarray:
    info = wav_info(wav)
    require_rate(info, SAMPLE_RATE, "diarization")
    return read_span(wav, 0, info.frames)


def _threads() -> int:
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def run_sherpa(wav: Path, cfg: DiarizationConfig, models_dir: Path) -> list[RawTurn]:
    import sherpa_onnx

    seg_dir = ensure_asset(models_dir, cfg.segmentation_model)
    seg_model = seg_dir / "model.onnx"
    emb_model = ensure_asset(models_dir, cfg.embedding_model)
    threads = _threads()
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(seg_model)
            ),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_model), num_threads=threads
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=cfg.num_speakers or -1, threshold=cfg.cluster_threshold
        ),
        min_duration_on=cfg.min_duration_on,
        min_duration_off=cfg.min_duration_off,
    )
    if not config.validate():
        raise ConfigError(
            f"invalid sherpa-onnx diarization config (segmentation={seg_model}, "
            f"embedding={emb_model}); delete the model files under {models_dir} to re-download"
        )
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)
    audio = _read_audio(wav)
    duration = len(audio) / SAMPLE_RATE
    last_log = [time.perf_counter()]

    def progress(done: int, total: int) -> int:
        now = time.perf_counter()
        if now - last_log[0] > 15.0:
            log.info("diarize: %d/%d chunks", done, total)
            last_log[0] = now
        return 0

    log.info("diarize: sherpa-onnx on %.1f min of audio (%d threads)", duration / 60, threads)
    result = sd.process(audio, callback=progress).sort_by_start_time()
    return [(float(r.start), float(r.end), str(r.speaker)) for r in result]


def annotation_turns(output: Any) -> list[RawTurn]:
    """Turns from a pyannote pipeline output.

    pyannote.audio >= 4 returns an object with ``exclusive_speaker_diarization`` (one speaker
    at a time, best for word assignment) and ``speaker_diarization``; 3.x returns the
    ``Annotation`` itself. Annotations expose ``itertracks(yield_label=True)``.
    """
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", None)
    if annotation is None:
        annotation = output
    if not hasattr(annotation, "itertracks"):
        raise TypeError(f"unsupported pyannote output type {type(output).__name__}")
    return [
        (float(segment.start), float(segment.end), str(label))
        for segment, _track, label in annotation.itertracks(yield_label=True)
    ]


def run_pyannote(wav: Path, cfg: DiarizationConfig) -> list[RawTurn]:
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise ConfigError(
            "diarization.backend 'pyannote' needs pyannote.audio: `uv pip install pyannote.audio` "
            "(installs torch), or set diarization.backend: sherpa-onnx"
        ) from exc
    token = os.environ.get(cfg.hf_token_env)
    if not token:
        raise ConfigError(
            f"diarization.backend 'pyannote' needs a Hugging Face token in ${cfg.hf_token_env}; "
            f"create one at https://huggingface.co/settings/tokens and accept the model terms at "
            f"https://huggingface.co/{cfg.pyannote_model}"
        )
    try:
        pipeline = Pipeline.from_pretrained(cfg.pyannote_model, token=token)
    except TypeError:  # pyannote.audio 3.x
        pipeline = Pipeline.from_pretrained(cfg.pyannote_model, use_auth_token=token)
    if pipeline is None:
        raise ConfigError(
            f"could not load {cfg.pyannote_model}; accept its terms at "
            f"https://huggingface.co/{cfg.pyannote_model} with the account of ${cfg.hf_token_env}"
        )
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    waveform = torch.from_numpy(_read_audio(wav))[None, :]
    kwargs = {"num_speakers": cfg.num_speakers} if cfg.num_speakers else {}
    output = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE}, **kwargs)
    return annotation_turns(output)


# ------------------------------------------------------------------ stage


def _pkg(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def model_name(cfg: DiarizationConfig) -> str:
    if cfg.backend == "pyannote":
        return cfg.pyannote_model
    return f"{cfg.segmentation_model} + {cfg.embedding_model}"


def diarize(wav: Path, cfg: DiarizationConfig, vad: VadResult, models_dir: Path) -> Diarization:
    if not cfg.enabled:
        return Diarization(
            enabled=False,
            backend="none",
            num_speakers=0,
            notes=["diarization disabled by configuration (diarization.enabled: false)"],
        )
    notes = [UNVERIFIED_NOTE]
    if not vad.regions:
        notes.append("no speech detected by VAD; diarization skipped")
        return Diarization(
            enabled=True, backend=cfg.backend, model=model_name(cfg), num_speakers=0, notes=notes
        )
    if cfg.backend == "pyannote":
        raw = run_pyannote(wav, cfg)
    else:
        raw = run_sherpa(wav, cfg, models_dir)
        notes.append(
            f"clustering: num_speakers={cfg.num_speakers}"
            if cfg.num_speakers
            else f"clustering: threshold={cfg.cluster_threshold} (speaker count estimated)"
        )
    turns = postprocess(raw, vad.regions)
    return Diarization(
        enabled=True,
        backend=cfg.backend,
        model=model_name(cfg),
        num_speakers=len({t.speaker for t in turns}),
        turns=turns,
        overlap_ratio=overlap_ratio(turns),
        notes=notes,
    )


class DiarizeStage(Stage):
    name = "diarize"
    version = "1"
    scope = "source"
    deps = ("ingest", "vad")
    description = "speaker diarization"

    def config_slice(self, ctx: RunContext) -> Any:
        d = ctx.cfg.diarization
        if not d.enabled:
            return {"enabled": False}
        common = {
            "backend": d.backend,
            "num_speakers": d.num_speakers,
            "post": [MERGE_GAP_S, MIN_TURN_S],
        }
        if d.backend == "pyannote":
            return {**common, "model": d.pyannote_model, "pyannote": _pkg("pyannote.audio")}
        return {
            **common,
            "segmentation": d.segmentation_model,
            "embedding": d.embedding_model,
            "threshold": None if d.num_speakers else d.cluster_threshold,
            "min_duration_on": d.min_duration_on,
            "min_duration_off": d.min_duration_off,
            "sherpa_onnx": _pkg("sherpa-onnx"),
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        vad = inputs["vad"].load(VAD_FILE, VadResult)
        t0 = time.perf_counter()
        result = diarize(audio_path(inputs["ingest"]), ctx.cfg.diarization, vad, ctx.cfg.models_dir)
        write_model(out_dir / DIARIZATION_FILE, result)
        return {
            "backend": result.backend,
            "num_speakers": result.num_speakers,
            "turns": len(result.turns),
            "overlap_ratio": result.overlap_ratio,
            "diarize_s": round(time.perf_counter() - t0, 2),
        }
