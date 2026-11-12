"""A black head segment is detected by QA and repaired by trimming the clip start."""

from __future__ import annotations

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
from clipper.media.ffmpeg import Tools, detect_black, probe
from clipper.schemas.edl import EDL
from clipper.schemas.qa import QAReport
from clipper.storage.io import read_model
from conftest import concat_audio, synthesize_speech

pytestmark = pytest.mark.media

BLACK_S = 1.2
LEAD_S = 1.6


def test_black_head_is_trimmed(cfg: AppConfig, tools: Tools, tmp_path: Path) -> None:
    phrases = ["The picture starts black.", "Quality control trims it away."]
    parts = [synthesize_speech(p, tmp_path / f"p{i}.wav") for i, p in enumerate(phrases)]
    speech = concat_audio(tools, parts, tmp_path / "speech.wav", gap_s=0.4)
    total = LEAD_S + wav_duration(speech)
    video = tmp_path / "black_head.mp4"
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
            str(speech),
            "-vf",
            f"fade=t=in:st={BLACK_S}:d=0.04",
            "-af",
            f"adelay={int(LEAD_S * 1000)}:all=1,apad",
            "-t",
            f"{total:.3f}",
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
            str(video),
        ],
        check=True,
    )
    spans = []
    t = LEAD_S
    for p, wav in zip(phrases, parts, strict=True):
        d = wav_duration(wav)
        spans.append((p, t + 0.05, t + d - 0.05))
        t += d + 0.4
    clip_end = min(total, spans[-1][2] + 0.4)
    clip = make_clip("blk", "", "", 0.0, clip_end, phrase_words(spans), title="")
    cfg = cfg.model_copy(
        update={
            "qa": cfg.qa.model_copy(update={"asr_verify": False}),
            "vision": cfg.vision.model_copy(update={"dense_fps": 0.0}),
            "render": cfg.render.model_copy(
                update={
                    "aspects": ["16:9"],
                    "sizes": {"16:9": (640, 360)},
                    "export": cfg.render.export.model_copy(update={"preset": "veryfast"}),
                }
            ),
        }
    )
    src_dur = float(probe(tools, video)["format"]["duration"])
    pipe, job_dir = build_pipeline(cfg, video, [clip], moving_face_visual(src_dur), src_dur)
    out = pipe.ensure("render")

    report = read_model(out.path("qa/blk_16x9.json"), QAReport)
    assert report.passed, [(c.name, c.message) for c in report.failed]
    repairs = [r for r in report.repairs if r.issue == "black_frames"]
    assert len(repairs) == 1 and repairs[0].succeeded
    assert "trim black head" in repairs[0].action

    final = read_model(out.path("edl_final.json"), EDL).clips[0]
    assert final.start == pytest.approx(BLACK_S, abs=0.06)
    assert final.end == pytest.approx(clip_end, abs=1e-3)
    assert final.words[0].start == pytest.approx(clip.words[0].start - final.start, abs=1e-3)
    mp4 = job_dir / str(final.renders[0].output)
    assert not detect_black(tools, mp4, min_duration=cfg.qa.black_min_s)
    assert float(probe(tools, mp4)["format"]["duration"]) == pytest.approx(
        clip_end - final.start, abs=0.05
    )
