"""Downloadable model files (face detection, audio tagging, diarization).

Assets are fetched once into ``<models_dir>/<name>`` and reused; whisper models are
handled by faster-whisper/huggingface_hub under ``<models_dir>/whisper``.
Licenses are listed so ``clipper doctor`` and docs can surface them.
"""

from __future__ import annotations

import logging
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from clipper.errors import ModelDownloadError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    license: str
    archive: bool = False


ASSETS: dict[str, Asset] = {}


def _register(asset: Asset) -> None:
    ASSETS[asset.name] = asset


_register(
    Asset(
        name="face_detection_yunet_2023mar.onnx",
        url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx",
        license="MIT (OpenCV Zoo YuNet)",
    )
)
_register(
    Asset(
        name="blaze_face_short_range.tflite",
        url="https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
        license="Apache-2.0 (MediaPipe)",
    )
)
_register(
    Asset(
        name="face_landmarker.task",
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task",
        license="Apache-2.0 (MediaPipe)",
    )
)
_register(
    Asset(
        name="yamnet.tflite",
        url="https://storage.googleapis.com/mediapipe-models/audio_classifier/"
        "yamnet/float32/latest/yamnet.tflite",
        license="Apache-2.0 (YAMNet via MediaPipe)",
    )
)
_register(
    Asset(
        name="sherpa-onnx-pyannote-segmentation-3-0",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
        "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        license="MIT (pyannote/segmentation-3.0, converted by k2-fsa)",
        archive=True,
    )
)
for _emb, _lic in (
    ("3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx", "Apache-2.0 (3D-Speaker)"),
    ("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", "Apache-2.0 (3D-Speaker)"),
    ("nemo_en_titanet_small.onnx", "CC-BY-4.0 (NVIDIA NeMo TitaNet)"),
    ("wespeaker_en_voxceleb_resnet34_LM.onnx", "Apache-2.0 (WeSpeaker)"),
):
    _register(
        Asset(
            name=_emb,
            url="https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            f"speaker-recongition-models/{_emb}",
            license=_lic,
        )
    )


def asset_path(models_dir: Path, name: str) -> Path:
    return models_dir / name


def ensure_asset(models_dir: Path, name: str, *, timeout: float = 120.0) -> Path:
    """Return the local path of ``name``, downloading (and extracting) it on first use."""
    if name not in ASSETS:
        raise ModelDownloadError(f"unknown model asset {name!r}")
    asset = ASSETS[name]
    dest = asset_path(models_dir, name)
    if dest.exists():
        return dest
    models_dir.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s (%s)", name, asset.license)
    with tempfile.TemporaryDirectory(dir=models_dir) as tmp:
        tmp_file = Path(tmp) / "download"
        try:
            request = urllib.request.Request(asset.url, headers={"User-Agent": "ai-video-clipper"})
            with (
                urllib.request.urlopen(request, timeout=timeout) as resp,
                tmp_file.open("wb") as fh,
            ):
                shutil.copyfileobj(resp, fh)
        except OSError as exc:
            raise ModelDownloadError(f"failed to download {name} from {asset.url}: {exc}") from exc
        if asset.archive:
            extract_root = Path(tmp) / "extract"
            with tarfile.open(tmp_file) as tar:
                tar.extractall(extract_root, filter="data")
            produced = extract_root / name
            if not produced.is_dir():
                raise ModelDownloadError(f"archive for {name} did not contain {name}/")
            shutil.move(str(produced), dest)
        else:
            shutil.move(str(tmp_file), dest)
    return dest
