"""Face detection (YuNet / MediaPipe) and mouth activity (MediaPipe FaceLandmarker).

All geometry returned here is normalized to the frame passed in (0..1). Model objects are
cached per process (loading YuNet/MediaPipe graphs costs far more than one inference).

Detection runs on a small analysis frame; mouth activity runs on face crops taken from a
higher resolution frame (when the caller has one), because MediaPipe's landmarker expects the
face to fill most of its input and blendshapes from a 50 px face are mostly noise.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from clipper.assets import ensure_asset
from clipper.config import VisionConfig
from clipper.errors import ClipperError
from clipper.smart_app_control import refusal_note

log = logging.getLogger(__name__)

YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
BLAZE_FACE_MODEL = "blaze_face_short_range.tflite"
LANDMARKER_MODEL = "face_landmarker.task"

# Landmarker crop: square around the face box, ``CROP_SCALE`` x the larger box side, resized to
# ``CROP_SIZE``. With 1.8x the face fills ~55% of the crop, which is where MediaPipe's internal
# short-range face detector is most reliable.
CROP_SCALE = 1.8
CROP_SIZE = 256


@dataclass(frozen=True, slots=True)
class RawFace:
    """Detector output for one face, normalized to the analysed frame."""

    x: float
    y: float
    w: float
    h: float
    score: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


class FaceDetector(Protocol):
    name: str

    def detect(self, frame_bgr: np.ndarray) -> list[RawFace]:
        """Faces in a BGR uint8 frame, sorted by descending score."""
        ...


def _clip_box(x: float, y: float, w: float, h: float, fw: int, fh: int) -> tuple[float, ...]:
    x0 = min(max(x, 0.0), float(fw))
    y0 = min(max(y, 0.0), float(fh))
    x1 = min(max(x + w, 0.0), float(fw))
    y1 = min(max(y + h, 0.0), float(fh))
    return x0 / fw, y0 / fh, (x1 - x0) / fw, (y1 - y0) / fh


def _to_faces(
    boxes: list[tuple[float, float, float, float, float]], fw: int, fh: int, min_score: float
) -> list[RawFace]:
    out: list[RawFace] = []
    for x, y, w, h, score in boxes:
        if score < min_score:
            continue
        nx, ny, nw, nh = _clip_box(x, y, w, h, fw, fh)
        if nw <= 0.0 or nh <= 0.0:
            continue
        out.append(RawFace(nx, ny, nw, nh, float(score)))
    out.sort(key=lambda f: (-f.score, f.x, f.y))
    return out


class YuNetDetector:
    """YuNet (OpenCV Zoo, 2023mar) run with ONNX Runtime.

    Measured on this project's target machine, ORT runs the model at ~24 ms CPU per frame
    (single thread) versus ~45 ms for OpenCV 5's ``FaceDetectorYN`` (new DNN engine) on fewer
    pixels, with identical boxes. The ONNX graph has a static 1x3x640x640 input, so frames are
    scaled to fit 640x640 (never upscaled) and zero-padded bottom/right, as OpenCV does.
    Post-processing mirrors OpenCV's ``FaceDetectorYN``: score = sqrt(cls * obj) per prior,
    box = ((col + dx) * stride, (row + dy) * stride, exp(dw) * stride, exp(dh) * stride), NMS.
    onnxruntime ships with faster-whisper (a core dependency).
    """

    name = "yunet"
    INPUT = 640
    STRIDES = (8, 16, 32)
    NMS_IOU = 0.3
    TOP_K = 50

    def __init__(self, model_path: Path, min_score: float) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ClipperError(
                f"onnxruntime is required for the YuNet face detector ({exc}); reinstall the "
                "project environment or set vision.detector=mediapipe"
            ) from exc
        self.min_score = min_score
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 4))
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self._outputs = [o.name for o in self._session.get_outputs()]
        self._blob = np.zeros((1, 3, self.INPUT, self.INPUT), np.float32)
        self._lock = threading.Lock()

    def detect(self, frame_bgr: np.ndarray) -> list[RawFace]:
        fh, fw = frame_bgr.shape[:2]
        scale = min(1.0, self.INPUT / fw, self.INPUT / fh)
        img = frame_bgr
        if scale < 1.0:
            size = (max(1, round(fw * scale)), max(1, round(fh * scale)))
            img = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
        ih, iw = img.shape[:2]
        with self._lock:
            self._blob.fill(0.0)
            self._blob[0, :, :ih, :iw] = img.transpose(2, 0, 1)
            outs = dict(
                zip(self._outputs, self._session.run(None, {"input": self._blob}), strict=True)
            )
        boxes: list[list[float]] = []
        scores: list[float] = []
        for st in self.STRIDES:
            cls = np.clip(outs[f"cls_{st}"][0, :, 0], 0.0, 1.0)
            obj = np.clip(outs[f"obj_{st}"][0, :, 0], 0.0, 1.0)
            score = np.sqrt(cls * obj)
            keep = np.nonzero(score >= self.min_score)[0]
            if keep.size == 0:
                continue
            bb = outs[f"bbox_{st}"][0, keep]
            cols = self.INPUT // st
            cx = (keep % cols + bb[:, 0]) * st
            cy = (keep // cols + bb[:, 1]) * st
            w = np.exp(bb[:, 2]) * st
            h = np.exp(bb[:, 3]) * st
            boxes.extend(np.stack([cx - w / 2, cy - h / 2, w, h], axis=1).tolist())
            scores.extend(score[keep].tolist())
        if not boxes:
            return []
        idx = cv2.dnn.NMSBoxes(boxes, scores, self.min_score, self.NMS_IOU, top_k=self.TOP_K)
        inv = 1.0 / scale
        picked = []
        for i in np.asarray(idx, dtype=np.int64).reshape(-1):
            x, y, w, h = boxes[i]
            picked.append((x * inv, y * inv, w * inv, h * inv, scores[i]))
        return _to_faces(picked, fw, fh, self.min_score)


def _mp_vision() -> tuple[Any, Any, Any]:
    """(mediapipe module, tasks.vision module, BaseOptions class); raises ClipperError."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except Exception as exc:  # ImportError or broken native deps
        raise ClipperError(f"MediaPipe Tasks API unavailable: {exc}") from exc
    return mp, vision, BaseOptions


def _mp_image(frame_bgr: np.ndarray) -> Any:
    mp, _, _ = _mp_vision()
    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


class MediaPipeDetector:
    """MediaPipe Tasks FaceDetector (BlazeFace short range: best for faces near the camera)."""

    name = "mediapipe"

    def __init__(self, model_path: Path, min_score: float) -> None:
        _, vision, base_options = _mp_vision()
        self.min_score = min_score
        opts = vision.FaceDetectorOptions(
            base_options=base_options(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_score,
        )
        self._det = vision.FaceDetector.create_from_options(opts)
        self._lock = threading.Lock()

    def detect(self, frame_bgr: np.ndarray) -> list[RawFace]:
        fh, fw = frame_bgr.shape[:2]
        image = _mp_image(frame_bgr)
        with self._lock:
            result = self._det.detect(image)
        boxes = []
        for d in result.detections:
            bb = d.bounding_box
            score = float(d.categories[0].score) if d.categories else 0.0
            boxes.append(
                (float(bb.origin_x), float(bb.origin_y), float(bb.width), float(bb.height), score)
            )
        return _to_faces(boxes, fw, fh, self.min_score)


class MouthEstimator:
    """Per-face mouth openness (MediaPipe ``jawOpen`` blendshape, 0..1) from face crops."""

    def __init__(self, model_path: Path) -> None:
        _, vision, base_options = _mp_vision()
        opts = vision.FaceLandmarkerOptions(
            base_options=base_options(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._lock = threading.Lock()

    def mouth(self, frame_bgr: np.ndarray, face: RawFace) -> float | None:
        """jawOpen of the face inside ``face`` (normalized box on ``frame_bgr``); None if the
        landmarker does not find a face in the crop."""
        fh, fw = frame_bgr.shape[:2]
        side = CROP_SCALE * max(face.w * fw, face.h * fh)
        if side < 16:
            return None
        cx, cy = face.cx * fw, face.cy * fh
        x0, y0 = round(cx - side / 2), round(cy - side / 2)
        x1, y1 = round(cx + side / 2), round(cy + side / 2)
        # Pad (replicate) instead of shifting so the face stays centred for faces at the border.
        pad = (max(0, -y0), max(0, y1 - fh), max(0, -x0), max(0, x1 - fw))
        crop = frame_bgr[max(0, y0) : min(fh, y1), max(0, x0) : min(fw, x1)]
        if crop.size == 0:
            return None
        if any(pad):
            crop = cv2.copyMakeBorder(crop, *pad, cv2.BORDER_REPLICATE)
        interp = cv2.INTER_AREA if crop.shape[0] > CROP_SIZE else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=interp)
        image = _mp_image(crop)
        with self._lock:
            result = self._lm.detect(image)
        if not result.face_blendshapes:
            return None
        for cat in result.face_blendshapes[0]:
            if cat.category_name == "jawOpen":
                return float(min(1.0, max(0.0, cat.score)))
        return None


_CACHE: dict[tuple[str, ...], Any] = {}
_CACHE_LOCK = threading.Lock()


def get_detector(cfg: VisionConfig, models_dir: Path) -> FaceDetector:
    """Process-wide cached detector for ``cfg.detector`` / ``cfg.min_face_score``."""
    key = ("detector", cfg.detector, f"{cfg.min_face_score:.4f}", str(models_dir))
    with _CACHE_LOCK:
        if key not in _CACHE:
            if cfg.detector == "yunet":
                _CACHE[key] = YuNetDetector(
                    ensure_asset(models_dir, YUNET_MODEL), cfg.min_face_score
                )
            else:
                _CACHE[key] = MediaPipeDetector(
                    ensure_asset(models_dir, BLAZE_FACE_MODEL), cfg.min_face_score
                )
        det: FaceDetector = _CACHE[key]
        return det


def get_mouth_estimator(cfg: VisionConfig, models_dir: Path) -> tuple[MouthEstimator | None, str]:
    """Cached landmarker, or ``(None, reason)`` when disabled/unavailable (explicit degrade)."""
    if not cfg.mouth_activity:
        return None, "mouth activity disabled (vision.mouth_activity=false)"
    key = ("landmarker", str(models_dir))
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if isinstance(cached, MouthEstimator):
            return cached, ""
        if isinstance(cached, str):
            return None, cached
        try:
            est = MouthEstimator(ensure_asset(models_dir, LANDMARKER_MODEL))
        except Exception as exc:  # MediaPipe native failures surface as RuntimeError etc.
            reason = f"MediaPipe FaceLandmarker unavailable: {exc}{refusal_note(exc, 'mediapipe')}"
            log.warning("%s; mouth activity disabled", reason)
            _CACHE[key] = reason
            return None, reason
        _CACHE[key] = est
        return est, ""
