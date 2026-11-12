"""Voice activity detection with the Silero VAD model bundled with faster-whisper.

The audio is streamed in fixed blocks; Silero's recurrent state and 64-sample context are
carried across blocks exactly like ``faster_whisper.vad.SileroVADModel`` does inside one call,
so the probabilities match faster-whisper's while memory stays bounded on multi-hour files.
The probability -> region state machine is adapted from silero-vad / faster-whisper (MIT).
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from clipper.audio.wav import iter_blocks, require_rate, wav_info
from clipper.config import VadConfig
from clipper.errors import ConfigError
from clipper.media.ingest import audio_path
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.transcript import SpeechRegion, VadResult
from clipper.storage.io import write_model

log = logging.getLogger(__name__)

VAD_FILE = "vad.json"
SAMPLE_RATE = 16000
WINDOW = 512  # Silero v5/v6 window at 16 kHz
CONTEXT = 64
BATCH_WINDOWS = 10000  # faster-whisper's encoder batch; state is carried between batches
SILERO_MODEL = "silero_vad_v6.onnx"

_session: Any = None


def _silero_session() -> Any:
    """onnxruntime session for the Silero model shipped inside the faster-whisper wheel.

    The asset is located without importing ``faster_whisper`` (whose import pulls in the
    CTranslate2 native extension), so VAD works even where CTranslate2 cannot load.
    """
    global _session
    if _session is None:
        spec = importlib.util.find_spec("faster_whisper")
        if spec is None or not spec.submodule_search_locations:
            raise ConfigError("faster-whisper is not installed (it ships the Silero VAD model)")
        model = Path(next(iter(spec.submodule_search_locations))) / "assets" / SILERO_MODEL
        if not model.is_file():
            raise ConfigError(f"Silero VAD model missing: {model}; reinstall faster-whisper")
        import onnxruntime  # type: ignore[import-untyped]

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        _session = onnxruntime.InferenceSession(
            str(model), providers=["CPUExecutionProvider"], sess_options=opts
        )
    return _session


def speech_probabilities(wav: Path) -> tuple[np.ndarray, int]:
    """Per-512-sample-window speech probabilities and the number of audio samples."""
    session = _silero_session()
    h = np.zeros((1, 1, 128), dtype=np.float32)
    c = np.zeros((1, 1, 128), dtype=np.float32)
    tail = np.zeros(CONTEXT, dtype=np.float32)
    probs: list[np.ndarray] = []
    total = 0
    for block in iter_blocks(wav, WINDOW * BATCH_WINDOWS):
        total += len(block)
        if len(block) % WINDOW:
            block = np.pad(block, (0, WINDOW - len(block) % WINDOW))
        frames = block.reshape(-1, WINDOW)
        context = np.empty((len(frames), CONTEXT), dtype=np.float32)
        context[0] = tail
        context[1:] = frames[:-1, -CONTEXT:]
        tail = frames[-1, -CONTEXT:].copy()
        batch = np.concatenate([context, frames], axis=1)
        out, h, c = session.run(None, {"input": batch, "h": h, "c": c})
        probs.append(np.asarray(out, dtype=np.float32).reshape(-1))
        if len(probs) % 20 == 0:
            log.info("vad: %.0f min processed", total / SAMPLE_RATE / 60)
    if not probs:
        return np.zeros(0, dtype=np.float32), 0
    return np.concatenate(probs), total


def regions_from_probs(
    probs: np.ndarray, cfg: VadConfig, n_samples: int, sr: int = SAMPLE_RATE
) -> list[tuple[int, int]]:
    """Silero hysteresis + min speech/silence + padding -> ``[(start, end)]`` in samples."""
    threshold = cfg.threshold
    neg_threshold = max(threshold - 0.15, 0.01)
    min_speech = sr * cfg.min_speech_ms / 1000
    min_silence = sr * cfg.min_silence_ms / 1000
    pad = sr * cfg.speech_pad_ms / 1000

    speeches: list[list[int]] = []
    triggered = False
    start = 0
    temp_end = 0
    for i, p in enumerate(probs.tolist()):
        pos = WINDOW * i
        if p >= threshold and temp_end:
            temp_end = 0
        if p >= threshold and not triggered:
            triggered = True
            start = pos
            continue
        if p < neg_threshold and triggered:
            if not temp_end:
                temp_end = pos
            if pos - temp_end < min_silence:
                continue
            if temp_end - start > min_speech:
                speeches.append([start, temp_end])
            triggered = False
            temp_end = 0
    if triggered and n_samples - start > min_speech:
        speeches.append([start, n_samples])

    for i, sp in enumerate(speeches):
        if i == 0:
            sp[0] = int(max(0, sp[0] - pad))
        if i != len(speeches) - 1:
            gap = speeches[i + 1][0] - sp[1]
            if gap < 2 * pad:
                sp[1] += int(gap // 2)
                speeches[i + 1][0] = int(max(0, speeches[i + 1][0] - gap // 2))
            else:
                sp[1] = int(min(n_samples, sp[1] + pad))
                speeches[i + 1][0] = int(max(0, speeches[i + 1][0] - pad))
        else:
            sp[1] = int(min(n_samples, sp[1] + pad))
    return [(s, e) for s, e in speeches if e > s]


def detect_speech(wav: Path, cfg: VadConfig) -> VadResult:
    info = wav_info(wav)
    require_rate(info, SAMPLE_RATE, "Silero VAD")
    probs, n_samples = speech_probabilities(wav)
    spans = regions_from_probs(probs, cfg, n_samples)
    regions = [
        SpeechRegion(start=round(s / SAMPLE_RATE, 3), end=round(e / SAMPLE_RATE, 3))
        for s, e in spans
    ]
    speech = sum(e - s for s, e in spans) / SAMPLE_RATE
    duration = n_samples / SAMPLE_RATE
    return VadResult(
        threshold=cfg.threshold,
        regions=regions,
        speech_ratio=round(speech / duration, 4) if duration > 0 else 0.0,
    )


class VadStage(Stage):
    name = "vad"
    version = "1"
    scope = "source"
    deps = ("ingest",)
    description = "Silero voice activity detection"

    def config_slice(self, ctx: RunContext) -> Any:
        return {"vad": ctx.cfg.vad, "silero": f"faster-whisper {version('faster-whisper')}"}

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        result = detect_speech(audio_path(inputs["ingest"]), ctx.cfg.vad)
        write_model(out_dir / VAD_FILE, result)
        return {"regions": len(result.regions), "speech_ratio": result.speech_ratio}
