"""End-to-end: synthetic 6 s clip -> framing -> render (9:16 crop + 16:9 full) -> QA."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from render_helpers import (
    build_pipeline,
    make_clip,
    moving_face_visual,
    phrase_words,
    wav_duration,
)

from clipper.config import AppConfig
from clipper.media.ffmpeg import Tools, measure_loudness, probe
from clipper.schemas.edl import EDL, FramingSet
from clipper.schemas.qa import QAReport
from clipper.storage.io import read_model
from conftest import concat_audio, synthesize_speech

pytestmark = pytest.mark.media

PHRASES = ["Welcome to the clipper test.", "Captions follow every spoken word.", "This is the end."]


@pytest.fixture
def speech_video(tools: Tools, tmp_path: Path) -> tuple[Path, list[tuple[str, float, float]]]:
    parts = [synthesize_speech(p, tmp_path / f"p{i}.wav") for i, p in enumerate(PHRASES)]
    gap = 0.5
    audio = concat_audio(tools, parts, tmp_path / "speech.wav", gap_s=gap)
    spans: list[tuple[str, float, float]] = []
    t = 0.0
    for p, wav in zip(PHRASES, parts, strict=True):
        d = wav_duration(wav)
        spans.append((p, t + 0.05, t + d - 0.05))
        t += d + gap
    total = wav_duration(audio)
    video = tmp_path / "src.mp4"
    subprocess.run(
        [
            tools.ffmpeg,
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=640x360:rate=25:duration={total:.3f}",
            "-i",
            str(audio),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-shortest",
            str(video),
        ],
        check=True,
    )
    return video, spans


def test_render_synthetic_clip_both_aspects(
    cfg: AppConfig,
    tools: Tools,
    speech_video: tuple[Path, list[tuple[str, float, float]]],
) -> None:
    video, spans = speech_video
    info = probe(tools, video)
    src_dur = float(info["format"]["duration"])
    clip_start, clip_end = 0.0, min(src_dur, spans[-1][2] + 0.4)
    words = phrase_words([(t, s - clip_start, e - clip_start) for t, s, e in spans])
    clip = make_clip("c1", "", "", clip_start, clip_end, words, title="Synthetic test")
    cfg = cfg.model_copy(
        update={
            "qa": cfg.qa.model_copy(update={"asr_verify": False}),
            "vision": cfg.vision.model_copy(update={"dense_fps": 0.0}),
            "render": cfg.render.model_copy(
                update={
                    "sizes": {"9:16": (360, 640), "16:9": (640, 360), "1:1": (480, 480)},
                    "export": cfg.render.export.model_copy(update={"preset": "veryfast"}),
                }
            ),
        }
    )
    pipe, job_dir = build_pipeline(cfg, video, [clip], moving_face_visual(src_dur), src_dur)
    out = pipe.ensure("render")
    framing = read_model(pipe.ensure("framing").path("framing.json"), FramingSet)
    portrait = framing.get("c1", "9:16")
    landscape = framing.get("c1", "16:9")
    assert portrait is not None and landscape is not None
    assert {s.layout for s in portrait.segments} == {"crop"}
    assert [s.layout for s in landscape.segments] == ["full"]
    assert portrait.subject_coverage == pytest.approx(1.0)

    edl = read_model(out.path("edl_final.json"), EDL)
    renders = {r.aspect: r for r in edl.clips[0].renders}
    expected = clip_end - clip_start
    for aspect, (w, h) in (("9:16", (360, 640)), ("16:9", (640, 360))):
        spec = renders[aspect]
        mp4 = job_dir / str(spec.output)
        assert mp4.is_file()
        meta = probe(tools, mp4)
        v = next(s for s in meta["streams"] if s["codec_type"] == "video")
        assert (v["width"], v["height"]) == (w, h)
        assert v["pix_fmt"] == "yuv420p"
        assert abs(float(meta["format"]["duration"]) - expected) <= max(1 / 25, 0.05)
        assert int(v["nb_frames"]) == round(expected * 25)
        loud = measure_loudness(tools, mp4)
        assert abs(loud["integrated_lufs"] - cfg.render.export.loudness_lufs) <= 2.0
        report = read_model(out.path(f"qa/c1_{aspect.replace(':', 'x')}.json"), QAReport)
        failed = [
            (c.name, c.message) for c in report.checks if not c.passed and c.severity == "error"
        ]
        assert report.passed, failed
        assert spec.qa_passed is True
        folder = mp4.parent
        for ext in ("srt", "vtt", "ass"):
            assert (folder / f"{aspect.replace(':', 'x')}.{ext}").is_file()
        assert json.loads((folder / "metadata.json").read_text("utf-8"))["clip_id"] == "c1"

    # Unchanged re-run: framing and render both cached; items reused.
    pipe.invalidate()
    assert pipe.is_cached("framing") and pipe.is_cached("render")

    # Subtitle colour change: render re-runs (new items), framing stays cached.
    style = cfg.render.subtitles.model_copy(update={"highlight_color": "#00FF00"})
    pipe.ctx.cfg = cfg.model_copy(
        update={"render": cfg.render.model_copy(update={"subtitles": style})}
    )
    pipe.invalidate()
    assert pipe.is_cached("framing")
    assert not pipe.is_cached("render")
    out2 = pipe.ensure("render")
    assert out2.manifest.metrics["rendered"] == 1  # only the portrait style changed
    assert out2.manifest.metrics["cached"] == 1
