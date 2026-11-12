"""Shared per-frame face pipeline + dense span analysis (contract 2: ``analyze_span``).

``FrameAnalyzer`` is used by both the source-level ``visual`` stage (sparse, whole video) and
``analyze_span`` (dense, one clip). Frames are decoded at a *crop* resolution (<= 1280 px wide)
so the mouth landmarker sees enough pixels; face detection runs on an ``analysis_width``
downscale of the same frame.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Iterator, Sequence
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from clipper.config import VisionConfig
from clipper.errors import MediaError
from clipper.media.ffmpeg import Tools, iter_frames, parse_video_stream, probe, scaled_size
from clipper.schemas.transcript import SpeechRegion
from clipper.schemas.visual import FaceDet, FrameSample
from clipper.vision.faces import FaceDetector, MouthEstimator, get_detector, get_mouth_estimator
from clipper.vision.speaker import assign_active_speakers
from clipper.vision.tracking import FaceTracker, prune_and_renumber

log = logging.getLogger(__name__)

# Bump whenever analyze_span's output can change for the same inputs (detector, tracking,
# active-speaker logic): the framing stage fingerprints it to invalidate cached plans.
ANALYZER_VERSION = "1"

CROP_DECODE_WIDTH = 1280  # decode width used for landmarker crops (capped at source width)
MIN_TRACK_OBS = 2  # tracks seen in fewer samples are treated as false positives
PREFETCH_FRAMES = 16

_END = object()


class _Failure:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def prefetch[T](source: Iterator[T], depth: int = PREFETCH_FRAMES) -> Iterator[T]:
    """Iterate ``source`` in a background thread, ``depth`` items ahead.

    The ffmpeg frame pipe only buffers a few KB, so without this the decoder stalls whenever
    Python is busy analysing a frame and decode + analysis run back to back instead of in
    parallel (pipe reads, OpenCV and ONNX/TFLite inference all release the GIL).
    Exceptions from ``source`` are re-raised in the consumer; abandoning the iterator stops
    the producer and closes ``source`` (which terminates the ffmpeg process).
    """
    q: queue.Queue[object] = queue.Queue(maxsize=max(1, depth))
    stop = threading.Event()

    def put(item: object) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        try:
            for item in source:
                if not put(item):
                    break
        except BaseException as exc:
            put(_Failure(exc))
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()
            put(_END)

    worker = threading.Thread(target=produce, name="frame-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            item = q.get()
            if item is _END:
                break
            if isinstance(item, _Failure):
                raise item.exc
            yield item  # type: ignore[misc]
    finally:
        stop.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        worker.join()


def frame_sizes(
    src_w: int, src_h: int, analysis_width: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """(decode size, detection size): even, aspect-preserving, never upscaled."""
    det_w = min(analysis_width, src_w)
    dec_w = min(src_w, max(CROP_DECODE_WIDTH, det_w))
    return scaled_size(src_w, src_h, dec_w), scaled_size(src_w, src_h, det_w)


class FrameAnalyzer:
    """Detection + mouth activity + tracking for a time-ordered stream of frames."""

    def __init__(
        self,
        detector: FaceDetector,
        mouth: MouthEstimator | None,
        det_size: tuple[int, int],
        tracker: FaceTracker | None = None,
    ) -> None:
        self.detector = detector
        self.mouth = mouth
        self.det_size = det_size
        self.tracker = tracker or FaceTracker()
        self.frames = 0
        self.faces = 0
        self.det_s = 0.0
        self.lm_s = 0.0
        self.lm_calls = 0

    def process(
        self, t: float, frame: np.ndarray, scene: int, *, mouth_wanted: bool = True
    ) -> FrameSample:
        """Analyse one frame. Mouth activity (the costliest step: one landmarker pass per
        face) only matters for choosing between faces, so it is measured only when >= 2 faces
        are visible and the caller wants it (e.g. near speech); otherwise ``mouth=None``."""
        h, w = frame.shape[:2]
        small = frame
        if (w, h) != self.det_size:
            small = cv2.resize(frame, self.det_size, interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        raw = self.detector.detect(small)
        t1 = time.perf_counter()
        self.det_s += t1 - t0
        mouths: list[float | None] = [None] * len(raw)
        if self.mouth is not None and mouth_wanted and len(raw) >= 2:
            for i, face in enumerate(raw):
                mouths[i] = self.mouth.mouth(frame, face)
            self.lm_s += time.perf_counter() - t1
            self.lm_calls += len(raw)
        ids = self.tracker.update(t, raw, scene)
        self.frames += 1
        self.faces += len(raw)
        return FrameSample(
            t=round(t, 4),
            faces=[
                FaceDet(
                    track=tid,
                    x=round(f.x, 5),
                    y=round(f.y, 5),
                    w=round(f.w, 5),
                    h=round(f.h, 5),
                    score=round(f.score, 4),
                    mouth=None if m is None else round(m, 4),
                )
                for f, m, tid in zip(raw, mouths, ids, strict=True)
            ],
        )

    def timings(self) -> dict[str, float]:
        return {
            "frames": self.frames,
            "faces": self.faces,
            "detect_ms_per_frame": round(1000 * self.det_s / max(1, self.frames), 2),
            "landmark_ms_per_face": round(1000 * self.lm_s / max(1, self.lm_calls), 2),
        }


@cache
def _display_size(tools: Tools, video: str, mtime_ns: int) -> tuple[int, int]:
    data = probe(tools, Path(video))
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            return parse_video_stream(stream).display_size
    raise MediaError(f"no video stream in {video}")


class _CutDetector:
    """Cheap hard-cut flag for dense spans (HSV histogram distance between samples)."""

    def __init__(self, threshold: float = 0.55) -> None:
        self.threshold = threshold
        self._prev: np.ndarray | None = None
        self.scene = 0

    def update(self, frame: np.ndarray) -> int:
        thumb = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if self._prev is not None:
            dist = cv2.compareHist(self._prev, hist, cv2.HISTCMP_BHATTACHARYYA)
            if dist > self.threshold:
                self.scene += 1
        self._prev = hist
        return self.scene


def analyze_span(
    tools: Tools,
    cfg: VisionConfig,
    models_dir: Path,
    video: Path,
    *,
    start: float,
    end: float,
    fps: float,
    speech: list[SpeechRegion] | None,
) -> list[FrameSample]:
    """Dense faces + tracks + active speaker on [start, end) at ``fps`` (source seconds).

    Track ids are consistent within the span only. ``speech=None`` treats the whole span as
    speech (active speaker decided by mouth activity alone). Hard cuts inside the span are
    detected with a histogram test and split tracks unless the framing is unchanged.
    """
    if end <= start:
        return []
    if fps <= 0:
        raise ValueError("fps must be > 0")
    src_w, src_h = _display_size(tools, str(video), video.stat().st_mtime_ns)
    dec_size, det_size = frame_sizes(src_w, src_h, cfg.analysis_width)
    detector = get_detector(cfg, models_dir)
    mouth, why = get_mouth_estimator(cfg, models_dir)
    if mouth is None:
        log.info("analyze_span without mouth activity: %s", why)
    analyzer = FrameAnalyzer(detector, mouth, det_size)
    cuts = _CutDetector()
    samples: list[FrameSample] = []
    t0 = time.perf_counter()
    for t, frame in prefetch(
        iter_frames(tools, video, start=start, duration=end - start, fps=fps, size=dec_size)
    ):
        if t >= end:
            break
        samples.append(analyzer.process(t, frame, cuts.update(frame)))
    prune_and_renumber(samples, MIN_TRACK_OBS)
    regions = _clip_regions(speech, start, end) if speech is not None else None
    assign_active_speakers(samples, regions)
    stats = analyzer.timings()
    log.debug(
        "analyze_span %.1f-%.1f @%.1ffps: %d frames in %.2fs (%s)",
        start,
        end,
        fps,
        len(samples),
        time.perf_counter() - t0,
        stats,
    )
    return samples


def _clip_regions(speech: Sequence[SpeechRegion], start: float, end: float) -> list[SpeechRegion]:
    return [
        SpeechRegion(start=max(r.start, start), end=min(r.end, end))
        for r in speech
        if r.end > start and r.start < end
    ]
