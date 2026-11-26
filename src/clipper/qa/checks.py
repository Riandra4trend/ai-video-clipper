"""Automated QA of rendered clips. Every check returns a ``QACheck``; nothing raises for a
bad render (only for unusable inputs), so one report always lists all problems."""

from __future__ import annotations

import logging
import math
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from clipper.assets import ensure_asset
from clipper.config import AppConfig
from clipper.context.structure import ends_sentence, transcript_punctuated
from clipper.errors import ClipperError
from clipper.media.ffmpeg import (
    Tools,
    decode_errors,
    detect_black,
    detect_silence,
    measure_loudness,
    probe,
)
from clipper.render.audio import decode_mono, rms
from clipper.render.subtitles import (
    caption_texts,
    frame_tolerance,
    highlight_windows,
    normalize_words,
    parse_ass,
    parsed_highlights,
    sanitize_words,
    word_error_rate,
)
from clipper.schemas.edl import ClipEDL, FramingPlan, RenderSpec, SubtitleWord
from clipper.schemas.qa import QACheck, QAIssue, QAReport
from clipper.schemas.transcript import Word

log = logging.getLogger(__name__)

QA_VERSION = "2"  # 2: narrative check accepts pause-ended sentences in unpunctuated transcripts
EDGE_GAP_S = 0.03
"""A word closer than this to a cut counts as cut (boundary checks)."""
TAIL_S = 0.12
TAIL_RATIO = 0.5
"""Tail RMS above this share of the median speech RMS means audible speech at the cut."""
STRADDLE_S = 0.02
FACE_FRAMES = 5
DANGLING = {"and", "but", "so", "because", "or", "then", "also", "plus", "which", "cause"}
_TERMINAL = re.compile(r"[.!?…][\"')\]]*$")
_CODEC_NAMES = {"libx264": "h264", "h264_nvenc": "h264", "libx265": "hevc", "hevc_nvenc": "hevc"}


@dataclass(frozen=True)
class ShotRef:
    """Clip-relative shot span with its visual classification."""

    start: float
    end: float
    shot_type: str


@dataclass
class QAInputs:
    tools: Tools
    cfg: AppConfig
    clip: ClipEDL
    spec: RenderSpec
    video: Path
    ass_path: Path | None
    transcript_words: Sequence[Word] | None = None
    shots: Sequence[ShotRef] | None = None
    language: str | None = None
    transcriber: Callable[..., str] | None = None
    notes: list[str] = field(default_factory=list)


def _check(
    name: QAIssue, passed: bool, message: str, severity: str = "error", **measured: Any
) -> QACheck:
    return QACheck(
        name=name,
        passed=passed,
        severity="warning" if severity == "warning" else "error",
        message=message,
        measured=measured,
    )


# ---------------------------------------------------------------- boundaries (no render)


def boundary_checks(clip: ClipEDL, transcript: Sequence[Word] | None) -> list[QACheck]:
    """No word may straddle a cut and the first/last word must keep >= 30 ms to the cut."""
    duration = clip.end - clip.start
    words = sorted(clip.words, key=lambda w: w.start)
    inside = {w.source_word for w in words}
    out: list[QACheck] = []
    for side in ("start", "end"):
        problems: list[str] = []
        measured: dict[str, Any] = {}
        if words:
            if side == "start":
                gap = words[0].start
                measured["first_word_gap_s"] = round(gap, 3)
                if gap < EDGE_GAP_S:
                    problems.append(
                        f"first word {words[0].text!r} starts {gap * 1000:.0f} ms after the cut"
                    )
            else:
                last_end = max(w.end for w in words)
                gap = duration - last_end
                measured["last_word_gap_s"] = round(gap, 3)
                if gap < EDGE_GAP_S:
                    problems.append(
                        f"last word {words[-1].text!r} ends {gap * 1000:.0f} ms before the cut"
                    )
        cut = clip.start if side == "start" else clip.end
        if transcript is not None:
            straddling = [
                w
                for w in transcript
                if w.i not in inside and w.start < cut - STRADDLE_S and w.end > cut + STRADDLE_S
            ]
            partial = [
                w
                for w in transcript
                if w.i not in inside
                and min(w.end, clip.end) - max(w.start, clip.start) > STRADDLE_S
                and (w.start < clip.start + 1.0 if side == "start" else w.end > clip.end - 1.0)
            ]
            hits = {w.i: w for w in [*straddling, *partial]}
            if hits:
                names = ", ".join(repr(w.text) for w in list(hits.values())[:3])
                problems.append(
                    f"transcript word(s) {names} partially inside the clip at the {side} cut"
                )
                measured["straddling_words"] = sorted(hits)
        else:
            measured["transcript"] = "unavailable: checked clip words only"
        name: QAIssue = "boundary_start" if side == "start" else "boundary_end"
        out.append(
            _check(name, not problems, "; ".join(problems) or f"clean {side} cut", **measured)
        )
    return out


def cut_off_check(
    samples: np.ndarray, rate: int, words: Sequence[SubtitleWord], duration: float
) -> QACheck:
    """Audible speech in the final 120 ms while the last word reaches the cut -> error."""
    if samples.size == 0 or not words:
        return _check("cut_off_speech", True, "no audio or no words to compare")
    word_rms = []
    for w in words:
        a, b = int(w.start * rate), int(max(w.end, w.start + 0.02) * rate)
        seg = samples[max(0, a) : max(0, b)]
        if seg.size:
            word_rms.append(rms(seg))
    speech = float(np.median(word_rms)) if word_rms else 0.0
    end_idx = min(samples.size, round(duration * rate))
    tail = rms(samples[max(0, end_idx - int(TAIL_S * rate)) : end_idx])
    ratio = tail / speech if speech > 0 else 0.0
    last_end = max(w.end for w in words)
    reaches = last_end > duration - 0.05
    measured: dict[str, Any] = {
        "tail_rms": round(tail, 5),
        "speech_rms": round(speech, 5),
        "ratio": round(ratio, 3),
        "last_word_end": round(last_end, 3),
    }
    if ratio > TAIL_RATIO and reaches:
        return _check(
            "cut_off_speech",
            False,
            f"speech still audible at the cut (tail {ratio:.0%} of speech level)",
            **measured,
        )
    if ratio > TAIL_RATIO:
        return _check(
            "cut_off_speech",
            False,
            f"loud audio in the last {TAIL_S * 1000:.0f} ms ({ratio:.0%} of speech "
            "level) after the last word: possible untranscribed speech",
            severity="warning",
            **measured,
        )
    return _check("cut_off_speech", True, "tail is quiet", **measured)


def narrative_check(clip: ClipEDL, transcript: Sequence[Word] | None = None) -> QACheck:
    """Complete-sentence warning. The last word must close a sentence: punctuation, or a clear
    pause after it when the transcript leaves sentence ends unpunctuated."""
    words = sorted(clip.words, key=lambda w: w.start)
    if not words:
        return _check("narrative", False, "clip has no words", severity="warning")
    issues = []
    last = words[-1]
    complete = bool(_TERMINAL.search(last.text.strip()))
    if not complete and transcript:
        k = next((k for k, w in enumerate(transcript) if w.i == last.source_word), None)
        complete = k is not None and ends_sentence(transcript, k, transcript_punctuated(transcript))
    if not complete:
        issues.append(f"ends mid-sentence ({last.text!r} closes no sentence)")
    first = normalize_words(words[0].text)
    if first and first[0] in DANGLING:
        issues.append(f"starts with a dangling connector {words[0].text!r}")
    return _check(
        "narrative", not issues, "; ".join(issues) or "complete sentences", severity="warning"
    )


# ---------------------------------------------------------------- render checks


def _video_stream(info: dict[str, Any]) -> dict[str, Any]:
    return next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})


def _rate(value: str | None) -> float:
    try:
        num, den = (value or "0/1").split("/")
        return float(num) / float(den) if float(den) else 0.0
    except ValueError:
        return 0.0


def duration_and_resolution(qi: QAInputs, info: dict[str, Any]) -> list[QACheck]:
    spec = qi.spec
    expected = qi.clip.end - qi.clip.start
    actual = float(info.get("format", {}).get("duration") or 0.0)
    tol = max(frame_tolerance(spec.fps), 0.05)
    v = _video_stream(info)
    vdur = float(v.get("duration") or 0.0)
    out = [
        _check(
            "duration",
            abs(actual - expected) <= tol,
            f"duration {actual:.3f}s vs expected {expected:.3f}s (tolerance {tol:.3f}s)",
            actual=round(actual, 4),
            video=round(vdur, 4),
            expected=round(expected, 4),
        )
    ]
    fps = _rate(v.get("avg_frame_rate"))
    codec = str(v.get("codec_name", ""))
    want_codec = _CODEC_NAMES.get(spec.export.video_codec, spec.export.video_codec)
    problems = []
    if (v.get("width"), v.get("height")) != (spec.width, spec.height):
        problems.append(f"size {v.get('width')}x{v.get('height')} != {spec.width}x{spec.height}")
    if abs(fps - spec.fps) > 0.01:
        problems.append(f"fps {fps:.3f} != {spec.fps:.3f}")
    if codec != want_codec:
        problems.append(f"codec {codec} != {want_codec}")
    if v.get("pix_fmt") != spec.export.pix_fmt:
        problems.append(f"pix_fmt {v.get('pix_fmt')} != {spec.export.pix_fmt}")
    out.append(
        _check(
            "resolution",
            not problems,
            "; ".join(problems) or "matches render spec",
            width=v.get("width"),
            height=v.get("height"),
            fps=round(fps, 4),
            codec=codec,
            pix_fmt=v.get("pix_fmt"),
        )
    )
    return out


def subtitle_checks(qi: QAInputs, words: Sequence[SubtitleWord]) -> list[QACheck]:
    style = qi.spec.subtitles
    if not style.enabled or qi.ass_path is None:
        return [
            _check("subtitle_sync", True, "subtitles disabled"),
            _check("subtitle_accuracy", True, "subtitles disabled"),
        ]
    events = parse_ass(qi.ass_path)
    tol = frame_tolerance(qi.spec.fps)
    expected = highlight_windows(words)
    out: list[QACheck] = []
    if style.word_highlight:
        parsed = parsed_highlights(events)
        bad: list[dict[str, Any]] = []
        for k, (s, e) in enumerate(expected):
            if e - s < 0.01:
                continue  # sub-centisecond word: not representable in ASS
            got = parsed.get(k)
            if got is None or abs(got[0] - s) > tol or abs(got[1] - e) > tol:
                bad.append(
                    {
                        "word": k,
                        "text": words[k].text,
                        "expected": [round(s, 3), round(e, 3)],
                        "got": [round(g, 3) for g in got] if got else None,
                    }
                )
        out.append(
            _check(
                "subtitle_sync",
                not bad,
                f"{len(bad)} word highlight(s) off by more than one frame"
                if bad
                else f"all {len(expected)} highlights within one frame",
                tolerance_s=round(tol, 4),
                mismatches=bad[:10],
            )
        )
    else:
        caps = [ev for ev in events if ev.style == "Caption"]
        bad_words = [
            w.text
            for w in words
            if w.end - w.start >= 0.01
            and not any(ev.start <= w.start + tol and ev.end >= w.end - tol for ev in caps)
            and not _covered(caps, w.start, w.end, tol)
        ]
        out.append(
            _check(
                "subtitle_sync",
                not bad_words,
                f"{len(bad_words)} word(s) not on screen while spoken"
                if bad_words
                else "captions on screen for every word",
                words=bad_words[:10],
            )
        )
    shown = normalize_words(" ".join(caption_texts(events)))
    spoken = normalize_words(" ".join(w.text for w in words))
    same = shown == spoken
    first_diff = next(
        (i for i, (a, b) in enumerate(zip(shown, spoken, strict=False)) if a != b),
        min(len(shown), len(spoken)),
    )
    out.append(
        _check(
            "subtitle_accuracy",
            same,
            "caption text equals the clip transcript"
            if same
            else f"caption text differs from transcript at word {first_diff}",
            caption_words=len(shown),
            transcript_words=len(spoken),
            context=" ".join(shown[max(0, first_diff - 3) : first_diff + 3]),
        )
    )
    return out


def _covered(caps: Sequence[Any], start: float, end: float, tol: float) -> bool:
    """Word interval covered by a union of consecutive caption events."""
    t = start + tol
    for ev in sorted(caps, key=lambda e: e.start):
        if ev.start <= t < ev.end:
            t = ev.end
    return t >= end - tol


def asr_check(qi: QAInputs, words: Sequence[SubtitleWord]) -> QACheck:
    qa = qi.cfg.qa
    if not qa.asr_verify:
        return _check("subtitles_unverifiable", True, "ASR verification disabled")
    transcriber = qi.transcriber
    model = qa.asr_verify_model
    try:
        from clipper.asr.transcribe import quick_transcribe, resolve_asr

        if model == "auto":  # as good as the transcription itself on this machine
            model = resolve_asr(qi.cfg.asr.model, qi.cfg.asr.device).model
        transcriber = transcriber or quick_transcribe
    except ImportError as exc:
        return _check(
            "subtitles_unverifiable",
            False,
            f"ASR verification unavailable ({exc})",
            severity="warning",
        )
    try:
        heard = transcriber(
            qi.video, model=model, models_dir=qi.cfg.models_dir, language=qi.language
        )
    except ClipperError as exc:
        return _check(
            "subtitles_unverifiable", False, f"ASR verification failed: {exc}", severity="warning"
        )
    ref = normalize_words(" ".join(w.text for w in words))
    hyp = normalize_words(heard)
    wer = word_error_rate(ref, hyp)
    ok = wer <= qa.max_wer
    return _check(
        "subtitles_unverifiable",
        ok,
        f"ASR re-check WER {wer:.1%} (max {qa.max_wer:.0%})"
        + ("" if ok else ": burned captions may not match the audio; needs human review"),
        wer=round(wer, 4),
        model=model,
        heard=heard[:500],
    )


def media_checks(qi: QAInputs) -> list[QACheck]:
    tools, qa, export = qi.tools, qi.cfg.qa, qi.spec.export
    out: list[QACheck] = []
    blacks = detect_black(tools, qi.video, min_duration=qa.black_min_s)
    out.append(
        _check(
            "black_frames",
            not blacks,
            f"{len(blacks)} black run(s) >= {qa.black_min_s}s" if blacks else "no black runs",
            runs=[[round(s, 3), round(e, 3)] for s, e in blacks],
        )
    )
    errors = decode_errors(tools, qi.video)
    out.append(
        _check(
            "corrupt",
            not errors,
            f"{len(errors)} decode error(s)" if errors else "decodes cleanly",
            errors=errors[:5],
        )
    )
    loud: dict[str, Any] = dict(measure_loudness(tools, qi.video))
    if export.normalize_audio:
        delta = loud["integrated_lufs"] - export.loudness_lufs
        out.append(
            _check(
                "loudness",
                abs(delta) <= qa.loudness_tolerance,
                f"integrated {loud['integrated_lufs']:.1f} LUFS vs target "
                f"{export.loudness_lufs:.1f} (tolerance {qa.loudness_tolerance})",
                **loud,
            )
        )
    else:
        out.append(_check("loudness", True, "normalization disabled", **loud))
    tp_limit = export.true_peak_db + 0.5
    out.append(
        _check(
            "clipping",
            loud["true_peak_db"] <= tp_limit,
            f"true peak {loud['true_peak_db']:.1f} dBTP (limit {tp_limit:.1f})",
            true_peak_db=loud["true_peak_db"],
        )
    )
    silences = detect_silence(
        tools, qi.video, noise_db=qa.silence_db, min_duration=qa.max_silence_s
    )
    out.append(
        _check(
            "unexpected_silence",
            not silences,
            f"{len(silences)} silence(s) longer than {qa.max_silence_s}s"
            if silences
            else "no long silences",
            severity="warning",
            runs=[[round(s, 2), round(e, 2) if math.isfinite(e) else None] for s, e in silences],
        )
    )
    return out


# ---------------------------------------------------------------- framing checks


def grab_frame(tools: Tools, video: Path, t: float, size: tuple[int, int]) -> np.ndarray | None:
    """One decoded BGR frame at ``t`` scaled to ``size`` (None when nothing decodes)."""
    w, h = size
    proc = subprocess.run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{t:.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-vf",
            f"scale={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or len(proc.stdout) < w * h * 3:
        return None
    return np.frombuffer(proc.stdout[: w * h * 3], dtype=np.uint8).reshape(h, w, 3)


class _FaceDetector:
    def __init__(self, model: Path) -> None:
        import cv2

        self._cv2 = cv2
        self._det = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.7, 0.3, 50)

    def detect(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        h, w = frame.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(frame)
        if faces is None:
            return []
        return [(float(f[0]), float(f[1]), float(f[2]), float(f[3])) for f in faces]


def _crop_times(plan: FramingPlan, n: int) -> list[float]:
    spans = [(s.start, s.end) for s in plan.segments if s.layout in ("crop", "split")]
    total = sum(e - s for s, e in spans)
    if total <= 0:
        return []
    out = []
    for k in range(n):
        target = total * (k + 0.5) / n
        for s, e in spans:
            if target <= e - s:
                out.append(s + target)
                break
            target -= e - s
    return out


def framing_checks(qi: QAInputs) -> list[QACheck]:
    plan = qi.spec.framing
    qa = qi.cfg.qa
    out: list[QACheck] = []
    if plan is None:
        return [
            _check("subject_framing", True, "no framing plan (plain scale)"),
            _check("visual_info_outside", True, "no framing plan"),
        ]
    measured: dict[str, Any] = {"subject_coverage": plan.subject_coverage}
    problems = []
    if plan.subject_coverage < qa.min_subject_coverage:
        problems.append(
            f"speaker face fully visible {plan.subject_coverage:.0%} of speech "
            f"(min {qa.min_subject_coverage:.0%})"
        )
    times = _crop_times(plan, FACE_FRAMES)
    edge_hits: list[dict[str, Any]] = []
    if times:
        try:
            detector = _FaceDetector(
                ensure_asset(qi.cfg.models_dir, "face_detection_yunet_2023mar.onnx")
            )
        except (ClipperError, AttributeError) as exc:
            measured["face_check"] = f"skipped: face detector unavailable ({exc})"
            detector = None
        if detector is not None:
            size = (plan.width // 2, plan.height // 2)
            checked = 0
            for t in times:
                frame = grab_frame(qi.tools, qi.video, t, size)
                if frame is None:
                    continue
                checked += 1
                seg = next((s for s in plan.segments if s.start <= t < s.end), plan.segments[-1])
                panels = [p.dest for p in seg.panels] or [(0.0, 0.0, 1.0, 1.0)]
                hit = _edge_touch(detector, frame, panels)
                if hit:
                    edge_hits.append({"t": round(t, 2), "segment_start": seg.start, **hit})
            measured["frames_checked"] = checked
    if edge_hits:
        problems.append(f"subject face touches the frame edge in {len(edge_hits)} sampled frame(s)")
        measured["edge_hits"] = edge_hits
    out.append(
        _check(
            "subject_framing",
            not problems,
            "; ".join(problems) or f"subject framed ({plan.subject_coverage:.0%} coverage)",
            **measured,
        )
    )
    screen_crops = []
    for seg in plan.segments:
        if seg.layout not in ("crop", "split"):
            continue
        for shot in qi.shots or []:
            ov = min(seg.end, shot.end) - max(seg.start, shot.start)
            if shot.shot_type == "screen" and ov > 0.5:
                screen_crops.append({"segment": [seg.start, seg.end], "overlap_s": round(ov, 2)})
    if qi.shots is None:
        out.append(
            _check(
                "visual_info_outside", True, "shot classification unavailable", severity="warning"
            )
        )
    else:
        out.append(
            _check(
                "visual_info_outside",
                not screen_crops,
                f"{len(screen_crops)} cropped segment(s) over screen/slide content"
                if screen_crops
                else "no screen content cropped",
                segments=screen_crops,
            )
        )
    return out


def _edge_touch(
    detector: _FaceDetector, frame: np.ndarray, panels: Sequence[tuple[float, float, float, float]]
) -> dict[str, Any] | None:
    """Largest face of each panel touching that panel's edge (bystander faces ignored)."""
    h, w = frame.shape[:2]
    faces = detector.detect(frame)
    for px, py, pw, ph in panels:
        x0, y0, x1, y1 = px * w, py * h, (px + pw) * w, (py + ph) * h
        inside = [f for f in faces if x0 <= f[0] + f[2] / 2 < x1 and y0 <= f[1] + f[3] / 2 < y1]
        if not inside:
            continue
        fx, fy, fw, fh = max(inside, key=lambda f: f[2] * f[3])
        tol = 2.0
        if fx <= x0 + tol or fy <= y0 + tol or fx + fw >= x1 - tol or fy + fh >= y1 - tol:
            return {
                "face": [round(fx / w, 3), round(fy / h, 3), round(fw / w, 3), round(fh / h, 3)],
                "panel": [px, py, pw, ph],
            }
    return None


# ---------------------------------------------------------------- driver


def run_checks(qi: QAInputs) -> QAReport:
    duration = qi.clip.end - qi.clip.start
    words = sanitize_words(qi.clip.words, duration)
    info = probe(qi.tools, qi.video)
    checks: list[QACheck] = []
    checks += duration_and_resolution(qi, info)
    checks += boundary_checks(qi.clip, qi.transcript_words)
    samples = decode_mono(qi.tools, qi.video)
    checks.append(cut_off_check(samples, 16000, words, duration))
    checks += subtitle_checks(qi, words)
    checks.append(asr_check(qi, words))
    checks += media_checks(qi)
    checks += framing_checks(qi)
    checks.append(narrative_check(qi.clip, qi.transcript_words))
    passed = not any(not c.passed and c.severity == "error" for c in checks)
    return QAReport(
        clip_id=qi.clip.clip_id,
        aspect=qi.spec.aspect,
        output=str(qi.video),
        passed=passed,
        checks=checks,
    )
