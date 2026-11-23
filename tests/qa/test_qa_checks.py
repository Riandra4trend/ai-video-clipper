"""QA checks and repair planning on synthetic clips (no media)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clipper.config import AppConfig, RenderConfig
from clipper.media.ffmpeg import Tools
from clipper.qa.checks import (
    QAInputs,
    asr_check,
    boundary_checks,
    cut_off_check,
    narrative_check,
    subtitle_checks,
)
from clipper.qa.repair import (
    fix_black,
    fix_end,
    fix_start,
    plan_clip_repair,
    plan_item_repair,
    rebuild_clip,
)
from clipper.render.subtitles import build_ass, chunk_captions
from clipper.schemas.edl import (
    ClipEDL,
    CropKey,
    EvidenceRefs,
    ExportSettings,
    FramingPlan,
    LayoutSegment,
    Panel,
    RenderSpec,
    SubtitleStyle,
    SubtitleWord,
)
from clipper.schemas.qa import QACheck
from clipper.schemas.transcript import Word

TOKENS = "We launched at dawn. The ride was rough and loud. Then everything went quiet".split()


def transcript() -> list[Word]:
    """Words 0.4 s apart (0.3 s long); a 0.6 s pause after each sentence end."""
    out: list[Word] = []
    t = 10.0
    for i, tok in enumerate(TOKENS):
        out.append(Word(i=i, text=tok, start=round(t, 3), end=round(t + 0.3, 3), prob=0.9))
        t += 0.4 + (0.6 if tok.endswith(".") else 0.0)
    return out


def clip_for(words: list[Word], first: int, last: int, start: float, end: float) -> ClipEDL:
    sub = [
        SubtitleWord(
            text=w.text,
            start=round(w.start - start, 4),
            end=round(w.end - start, 4),
            speaker="A",
            source_word=w.i,
        )
        for w in words[first : last + 1]
    ]
    return ClipEDL(
        clip_id="c",
        rank=1,
        status="approved",
        decision_source="human",
        source_sha256="x",
        source_path="x",
        start=start,
        end=end,
        content_start=words[first].start,
        content_end=words[last].end,
        sentence_start=0,
        sentence_end=1,
        transcript=" ".join(w.text for w in sub),
        words=sub,
        speakers=[],
        title="t",
        evidence=EvidenceRefs(sentence_ids=(0, 1)),
    )


def failing(name: str, **measured: object) -> QACheck:
    return QACheck(
        name=name,
        passed=False,
        severity="error",
        message=name,  # type: ignore[arg-type]
        measured=dict(measured),
    )


# ---------------------------------------------------------------- boundaries


def test_clean_boundaries_pass() -> None:
    tr = transcript()
    clip = clip_for(tr, 0, 3, tr[0].start - 0.12, tr[3].end + 0.35)
    assert all(c.passed for c in boundary_checks(clip, tr))


def test_tight_end_and_straddling_word_fail() -> None:
    tr = transcript()
    tight = clip_for(tr, 0, 3, tr[0].start - 0.12, tr[3].end + 0.01)
    by_name = {c.name: c for c in boundary_checks(tight, tr)}
    assert not by_name["boundary_end"].passed and by_name["boundary_start"].passed
    # Cut in the middle of word 5 ("ride"), which is not part of the clip.
    straddle = clip_for(tr, 0, 4, tr[0].start - 0.12, tr[5].start + 0.15)
    end = {c.name: c for c in boundary_checks(straddle, tr)}["boundary_end"]
    assert not end.passed and end.measured["straddling_words"] == [5]
    # Without the transcript only the clip-word invariants are checked.
    assert {c.name: c for c in boundary_checks(straddle, None)}["boundary_end"].passed


def test_cut_off_speech_detects_loud_tail_only_when_last_word_reaches_cut() -> None:
    rate = 16000
    words = [
        SubtitleWord(text="w", start=0.2 + i * 0.4, end=0.5 + i * 0.4, source_word=i)
        for i in range(5)
    ]
    duration = 2.3
    loud = np.random.default_rng(0).normal(0, 0.2, int(duration * rate)).astype(np.float32)
    quiet_tail = loud.copy()
    quiet_tail[int(1.9 * rate) :] *= 0.01
    cut_words = [*words[:-1], words[-1].model_copy(update={"end": duration - 0.01})]
    assert not cut_off_check(loud, rate, cut_words, duration).passed
    assert cut_off_check(loud, rate, cut_words, duration).severity == "error"
    assert cut_off_check(quiet_tail, rate, words, duration).passed
    untranscribed = cut_off_check(loud, rate, words, duration)
    assert not untranscribed.passed and untranscribed.severity == "warning"


def test_narrative_flags_dangling_start_and_open_end() -> None:
    tr = transcript()
    ok = clip_for(tr, 0, 3, 9.8, tr[3].end + 0.3)
    assert narrative_check(ok).passed
    # "and loud. Then everything": dangling connector start, no terminal punctuation.
    check = narrative_check(clip_for(tr, 8, 11, tr[8].start - 0.1, tr[11].end + 0.3))
    assert not check.passed and check.severity == "warning"
    assert "dangling" in check.message and "mid-sentence" in check.message


def test_narrative_accepts_pause_ended_sentences_when_asr_does_not_punctuate() -> None:
    tr: list[Word] = []
    t = 0.0
    for _ in range(12):  # unpunctuated phrases, 1 s pauses between them
        for tok in ("terus", "kita", "jalan", "bareng"):
            tr.append(Word(i=len(tr), text=tok, start=round(t, 3), end=round(t + 0.3, 3), prob=0.9))
            t += 0.4
        t += 1.0
    at_pause = clip_for(tr, 0, 7, 0.0, tr[7].end + 0.3)
    assert narrative_check(at_pause, tr).passed
    mid_phrase = narrative_check(clip_for(tr, 0, 6, 0.0, tr[6].end + 0.05), tr)
    assert not mid_phrase.passed and "mid-sentence" in mid_phrase.message


# ---------------------------------------------------------------- repairs


def test_fix_end_extends_to_next_sentence_end() -> None:
    tr = transcript()
    # Ends right after "ride" (index 5) mid-sentence; sentence ends at "loud." (index 9).
    clip = clip_for(tr, 0, 5, tr[0].start - 0.12, tr[5].end + 0.01)
    new_end, action = fix_end(clip, tr, RenderConfig()) or (0.0, "")
    assert "extend" in action
    assert tr[9].end + 0.03 <= new_end < tr[10].start
    fixed = rebuild_clip(clip, clip.start, new_end, tr)
    assert [w.source_word for w in fixed.words] == list(range(10))
    assert all(c.passed for c in boundary_checks(fixed, tr))


def test_fix_end_trims_back_when_no_sentence_end_within_3s() -> None:
    tr = [Word(i=i, text="word", start=i * 0.35, end=i * 0.35 + 0.3, prob=0.9) for i in range(40)]
    tr[10] = tr[10].model_copy(update={"text": "done."})
    clip = clip_for(tr, 0, 20, 0.0, tr[20].end + 0.01)
    new_end, action = fix_end(clip, tr, RenderConfig()) or (0.0, "")
    assert "trim" in action
    assert tr[10].end < new_end < tr[11].start


def _continuous(spec: list[tuple[str, float]]) -> list[Word]:
    """Words from (text, duration); a leading '+' on text means 'pause 0.5 s before'."""
    out: list[Word] = []
    t = 1.0
    for text, dur in spec:
        if text.startswith("+"):
            t += 0.5
            text = text[1:]
        out.append(Word(i=len(out), text=text, start=round(t, 3), end=round(t + dur, 3), prob=0.9))
        t += dur
    return out


def test_fix_end_extends_past_continuous_speech_to_sentence_end() -> None:
    # Real case (c020): "...there yet." runs into "As" with no gap; clean end 2.8 s later.
    tr = _continuous(
        [
            ("We're", 0.5),
            ("not", 0.12),
            ("quite", 0.22),
            ("there", 0.22),
            ("yet.", 0.22),
            ("As", 0.52),
            ("Jessica", 0.6),
            ("mentioned,", 0.56),
            ("+we've", 0.16),
            ("had", 0.16),
            ("salad.", 0.34),
            ("+Next", 0.3),
        ]
    )
    clip = clip_for(tr, 0, 4, tr[0].start - 0.12, tr[4].end)
    assert {c.name for c in boundary_checks(clip, tr) if not c.passed} == {"boundary_end"}
    new_end, action = fix_end(clip, tr, RenderConfig()) or (0.0, "")
    assert action == "extend end to the next sentence end"
    assert tr[10].end + 0.03 <= new_end <= tr[11].start - 0.03
    fixed = rebuild_clip(clip, clip.start, new_end, tr)
    assert all(c.passed for c in boundary_checks(fixed, tr))


def test_fix_end_trims_back_to_clean_sentence_end_when_none_ahead() -> None:
    tr = _continuous(
        [
            ("big", 0.3),
            ("leap.", 0.3),
            ("+We're", 0.3),
            ("not", 0.2),
            ("there", 0.2),
            ("yet.", 0.2),
            *[("and", 0.3)] * 12,
        ]
    )
    clip = clip_for(tr, 0, 5, tr[0].start - 0.12, tr[5].end)
    new_end, action = fix_end(clip, tr, RenderConfig()) or (0.0, "")
    assert action == "trim end back to the previous sentence end"
    assert tr[1].end + 0.03 <= new_end < tr[2].start


def test_fix_start_moves_cut_into_preceding_gap_or_trims() -> None:
    tr = transcript()
    # Start cut in the middle of "The" (index 4), first clip word is "ride".
    clip = clip_for(tr, 5, 9, tr[4].start + 0.1, tr[9].end + 0.3)
    new_start, action = fix_start(clip, tr, RenderConfig()) or (0.0, "")
    assert tr[3].end < new_start < tr[4].start  # pulls the straddling word in
    assert "pause" in action


def test_black_head_trim_stops_before_first_word() -> None:
    tr = transcript()
    clip = clip_for(tr, 0, 3, tr[0].start - 1.0, tr[3].end + 0.3)
    start, end, action = fix_black(clip, [(0.0, 0.8)], 25.0) or (0, 0, "")
    assert start == pytest.approx(clip.start + 0.8) and end == clip.end
    assert action == "trim black head 0.80s"
    start2, _, _ = fix_black(clip, [(0.0, 1.5)], 25.0) or (0, 0, "")
    assert start2 == pytest.approx(tr[0].start - 0.03)
    plan = plan_clip_repair(
        [failing("black_frames", runs=[[0.0, 0.8]])], clip, tr, RenderConfig(), 25.0
    )
    assert plan is not None and plan.kind == "reclip" and plan.clip is not None
    assert plan.clip.words[0].start == pytest.approx(0.2, abs=1e-3)


def test_item_repairs_reframe_screen_segment_and_remux_loudness() -> None:
    plan = FramingPlan(
        clip_id="c",
        aspect="9:16",
        width=1080,
        height=1920,
        method="face_track",
        subject_coverage=0.9,
        segments=[
            LayoutSegment(
                start=0,
                end=4,
                layout="crop",
                panels=[Panel(path=[CropKey(t=0, cx=0.5, cy=0.5)], track=0, dest=(0, 0, 1, 1))],
            ),
            LayoutSegment(
                start=4,
                end=9,
                layout="crop",
                panels=[Panel(path=[CropKey(t=4, cx=0.5, cy=0.5)], track=0, dest=(0, 0, 1, 1))],
            ),
        ],
    )
    spec = RenderSpec(
        aspect="9:16",
        width=1080,
        height=1920,
        fps=30,
        framing=plan,
        subtitles=SubtitleStyle(),
        export=ExportSettings(),
    )
    check = failing("visual_info_outside", segments=[{"segment": [4, 9], "overlap_s": 5.0}])
    repair = plan_item_repair([check], spec)
    assert repair is not None and repair.kind == "reframe" and repair.spec is not None
    assert repair.spec.framing is not None
    assert [s.layout for s in repair.spec.framing.segments] == ["crop", "fit"]
    loud = plan_item_repair([failing("loudness")], spec)
    assert loud is not None and loud.kind == "remux"
    assert plan_item_repair([failing("subtitles_unverifiable")], spec) is None


# ---------------------------------------------------------------- subtitle QA


def test_subtitle_sync_and_accuracy_detect_tampering(tmp_path: Path) -> None:
    tr = transcript()
    clip = clip_for(tr, 0, 9, tr[0].start - 0.12, tr[9].end + 0.35)
    style = SubtitleStyle()
    duration = clip.end - clip.start
    caps = chunk_captions(clip.words, style, 1080, 1920, duration)
    ass = build_ass(caps, style, 1080, 1920, duration=duration)
    spec = RenderSpec(
        aspect="9:16", width=1080, height=1920, fps=30.0, subtitles=style, export=ExportSettings()
    )
    path = tmp_path / "c.ass"

    def run(text: str) -> dict[str, QACheck]:
        path.write_text(text, encoding="utf-8")
        qi = QAInputs(
            tools=Tools("ffmpeg", "ffprobe"),
            cfg=AppConfig(),
            clip=clip,
            spec=spec,
            video=tmp_path / "x.mp4",
            ass_path=path,
        )
        return {c.name: c for c in subtitle_checks(qi, clip.words)}

    good = run(ass)
    assert good["subtitle_sync"].passed and good["subtitle_accuracy"].passed
    shifted = ass.replace("Dialogue: 0,0:00:00.12,", "Dialogue: 0,0:00:00.22,", 1)
    assert shifted != ass
    assert not run(shifted)["subtitle_sync"].passed
    assert not run(ass.replace("launched", "lunched"))["subtitle_accuracy"].passed


def test_caption_recheck_auto_uses_the_transcription_model(tmp_path: Path) -> None:
    tr = transcript()
    clip = clip_for(tr, 0, 3, tr[0].start - 0.12, tr[3].end + 0.35)
    used: list[str] = []

    def transcriber(video: Path, *, model: str, models_dir: Path, language: str | None) -> str:
        used.append(model)
        return "We launched at dawn."

    qi = QAInputs(
        tools=Tools("ffmpeg", "ffprobe"),
        cfg=AppConfig.model_validate({"asr": {"model": "medium"}}),
        clip=clip,
        spec=RenderSpec(
            aspect="9:16",
            width=1080,
            height=1920,
            fps=30.0,
            subtitles=SubtitleStyle(),
            export=ExportSettings(),
        ),
        video=tmp_path / "x.mp4",
        ass_path=None,
        language="en",
        transcriber=transcriber,
    )
    check = asr_check(qi, clip.words)
    assert used == ["medium"]  # resolved, never the literal "auto"
    assert check.passed and check.measured["model"] == "medium"
