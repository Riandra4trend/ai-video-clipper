"""One-encode rendering: ffmpeg decode pipe -> numpy compositor -> ffmpeg encode pipe.

The decoder seeks accurately to the clip start and emits BGR frames at the output frame
rate; the encoder takes those frames on stdin plus the audio of the very same source span
(same accurate seek), burns the ASS subtitles, normalizes loudness, mixes optional music
and writes H.264/AAC with ``+faststart``. Exactly ``round(duration * fps)`` frames are
encoded and the audio is padded/trimmed to ``duration``, so length and A/V sync are exact.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import IO, Any

import numpy as np

from clipper.errors import MediaError
from clipper.media.ffmpeg import Tools, probe
from clipper.render.audio import audio_graph
from clipper.render.compositor import Compositor
from clipper.schemas.edl import ExportSettings, FramingPlan, MusicSpec

log = logging.getLogger(__name__)

_NTSC = {24: Fraction(24000, 1001), 30: Fraction(30000, 1001), 60: Fraction(60000, 1001)}
COMPOSITE_WORKERS = 3
"""Frames composited concurrently (OpenCV ops release the GIL)."""


def fps_fraction(fps: float) -> Fraction:
    """Exact rational frame rate (NTSC rates recognised: 29.97 -> 30000/1001)."""
    for nominal, frac in _NTSC.items():
        if abs(fps - float(frac)) < 0.005 and abs(fps - nominal) > 0.005:
            return frac
    return Fraction(fps).limit_denominator(1001)


def output_fps(configured: float | None, source_fps: float) -> float:
    fps = configured if configured else min(source_fps or 30.0, 60.0)
    return round(float(fps_fraction(fps)), 6)


def frame_count(duration: float, fps: float) -> int:
    return max(1, round(duration * float(fps_fraction(fps))))


def source_color_matrix(tools: Tools, src: Path, height: int) -> str:
    """swscale matrix name for the source's YUV->RGB conversion."""
    data = probe(tools, src)
    streams: list[dict[str, Any]] = data.get("streams", [])
    stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    space = str(stream.get("color_space") or "").lower()
    if space in {"bt709"}:
        return "bt709"
    if space in {"smpte170m", "bt470bg", "bt601"}:
        return "bt601"
    if space.startswith("bt2020"):
        return "bt2020"
    return "bt709" if height >= 720 else "bt601"


def encoder_args(export: ExportSettings, fps: float) -> list[str]:
    gop = str(max(1, round(fps * 2)))
    codec = export.video_codec
    args = ["-c:v", codec]
    if codec == "libx264":
        args += ["-preset", export.preset, "-crf", str(export.crf), "-profile:v", "high"]
    elif codec == "libx265":
        args += ["-preset", export.preset, "-crf", str(export.crf), "-tag:v", "hvc1"]
    else:
        preset = export.preset if export.preset.startswith("p") else "p5"
        args += ["-preset", preset, "-rc", "vbr", "-cq", str(export.crf), "-b:v", "0"]
        if codec == "hevc_nvenc":
            args += ["-tag:v", "hvc1"]
    return [*args, "-g", gop, "-pix_fmt", export.pix_fmt]


@dataclass
class EncodeJob:
    source: Path
    src_size: tuple[int, int]
    color_matrix: str
    start: float
    duration: float
    fps: float
    plan: FramingPlan
    export: ExportSettings
    workdir: Path
    output_name: str
    ass_name: str | None = None
    fonts_dir: str | None = None
    background: str = "blur"
    audio_filter: str | None = None
    """Second-pass loudnorm filter (None = no normalization)."""
    music: MusicSpec | None = None
    music_path: Path | None = None


@dataclass
class EncodeStats:
    frames: int
    seconds: float
    composite_s: float
    padded_frames: int


def _ass_filter(name: str, fonts_dir: str | None) -> str:
    # Relative filename + cwd=workdir avoids escaping Windows drive colons in filter args.
    flt = f"ass=filename={name}"
    if fonts_dir:
        fd = Path(fonts_dir).resolve().as_posix().replace(":", "\\\\:")
        flt += f":fontsdir='{fd}'"
    return flt


def decode_command(tools: Tools, job: EncodeJob) -> list[str]:
    fr = fps_fraction(job.fps)
    return [
        tools.ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{job.start:.6f}",
        "-i",
        str(job.source),
        "-t",
        f"{job.duration + 1.0:.6f}",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"fps={fr.numerator}/{fr.denominator},"
        f"scale=in_color_matrix={job.color_matrix}:flags=bicubic,format=bgr24",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]


def encode_command(tools: Tools, job: EncodeJob) -> list[str]:
    fr = fps_fraction(job.fps)
    w, h = job.plan.width, job.plan.height
    cmd = [
        tools.ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-framerate",
        f"{fr.numerator}/{fr.denominator}",
        "-i",
        "pipe:0",
        "-ss",
        f"{job.start:.6f}",
        "-t",
        f"{job.duration + 0.5:.6f}",
        "-i",
        str(job.source),
    ]
    music_in = None
    if job.music is not None and job.music_path is not None:
        cmd += ["-stream_loop", "-1", "-i", str(job.music_path)]
        music_in = "2:a:0"
    vchain = "[0:v]"
    filters = []
    if job.ass_name:
        filters.append(_ass_filter(job.ass_name, job.fonts_dir))
    filters += ["scale=out_color_matrix=bt709:out_range=tv", f"format={job.export.pix_fmt}"]
    vchain += ",".join(filters) + "[vout]"
    achain = audio_graph(
        speech_in="1:a:0",
        music_in=music_in,
        duration=job.duration,
        norm=job.audio_filter,
        music=job.music,
        export=job.export,
    )
    n = frame_count(job.duration, job.fps)
    cmd += [
        "-filter_complex",
        f"{vchain};{achain}",
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        *encoder_args(job.export, job.fps),
        "-frames:v",
        str(n),
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:a",
        job.export.audio_codec,
        "-b:a",
        job.export.audio_bitrate,
        "-ar",
        str(job.export.audio_sample_rate),
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        job.output_name,
    ]
    return cmd


def _reader(
    stream: IO[bytes],
    frame_bytes: int,
    shape: tuple[int, int, int],
    n: int,
    out: queue.Queue[np.ndarray | BaseException | None],
) -> None:
    try:
        for _ in range(n):
            buf = stream.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            out.put(np.frombuffer(buf, dtype=np.uint8).reshape(shape))
        out.put(None)
    except BaseException as exc:  # surfaced in the consumer thread
        out.put(exc)


def _tail(path: Path, limit: int = 1500) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()[-limit:]
    except OSError:
        return ""


def render_clip(tools: Tools, job: EncodeJob) -> EncodeStats:
    """Render one clip x aspect into ``job.workdir / job.output_name``."""
    job.workdir.mkdir(parents=True, exist_ok=True)
    src_w, src_h = job.src_size
    n = frame_count(job.duration, job.fps)
    fps = float(fps_fraction(job.fps))
    compositor = Compositor(job.plan, src_w, src_h, job.background, frame_dt=1.0 / fps)

    def composite(frame: np.ndarray, t: float) -> tuple[np.ndarray, float]:
        c0 = time.perf_counter()
        out = np.ascontiguousarray(compositor.render(frame, t))
        return out, time.perf_counter() - c0

    dec_log = job.workdir / "decode.log"
    enc_log = job.workdir / "encode.log"
    t0 = time.perf_counter()
    composite_s = 0.0
    padded = 0
    with dec_log.open("wb") as dlog, enc_log.open("wb") as elog:
        dec = subprocess.Popen(decode_command(tools, job), stdout=subprocess.PIPE, stderr=dlog)
        enc = subprocess.Popen(
            encode_command(tools, job), stdin=subprocess.PIPE, stderr=elog, cwd=job.workdir
        )
        assert dec.stdout is not None and enc.stdin is not None
        frames: queue.Queue[np.ndarray | BaseException | None] = queue.Queue(maxsize=12)
        reader = threading.Thread(
            target=_reader,
            args=(dec.stdout, src_w * src_h * 3, (src_h, src_w, 3), n, frames),
            daemon=True,
        )
        reader.start()
        last: np.ndarray | None = None
        submitted = written = 0
        exhausted = False
        pending: deque[Future[tuple[np.ndarray, float]]] = deque()
        # Frames are independent: composite a few ahead on worker threads (OpenCV releases
        # the GIL) while the main thread streams finished frames to the encoder in order.
        pool = ThreadPoolExecutor(max_workers=COMPOSITE_WORKERS, thread_name_prefix="compose")
        try:
            while written < n:
                while submitted < n and len(pending) < 2 * COMPOSITE_WORKERS:
                    item = None if exhausted else frames.get()
                    if isinstance(item, BaseException):
                        raise MediaError(f"decoder pipe failed: {item}") from item
                    if item is None:
                        exhausted = True
                        if last is None:
                            raise MediaError(
                                f"no frames decoded from {job.source} at {job.start:.3f}s: "
                                f"{_tail(dec_log)}"
                            )
                        frame = last
                        padded += 1
                    else:
                        frame = item
                    last = frame
                    pending.append(pool.submit(composite, frame, submitted / fps))
                    submitted += 1
                out, spent = pending.popleft().result()
                composite_s += spent
                try:
                    enc.stdin.write(memoryview(out).cast("B"))
                except (BrokenPipeError, OSError) as exc:
                    raise MediaError(f"encoder stopped early: {_tail(enc_log)}") from exc
                written += 1
        finally:
            for fut in pending:
                fut.cancel()
            pool.shutdown(wait=True)
            with contextlib.suppress(OSError):
                enc.stdin.close()
            if dec.poll() is None:
                dec.kill()
            dec.stdout.close()
            dec.wait()
            while True:  # unblock the reader if it is waiting on a full queue
                try:
                    frames.get_nowait()
                except queue.Empty:
                    break
            reader.join(timeout=5)
            code = enc.wait()
    if code != 0:
        raise MediaError(f"ffmpeg encode failed (exit {code}): {_tail(enc_log)}")
    if padded > 1:
        log.warning(
            "%s: decoder ended early, repeated last frame %d times", job.output_name, padded
        )
    return EncodeStats(
        frames=n, seconds=time.perf_counter() - t0, composite_s=composite_s, padded_frames=padded
    )
