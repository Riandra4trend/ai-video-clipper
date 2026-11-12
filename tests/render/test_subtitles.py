"""Caption chunking, ASS colours/highlight timing and SRT/VTT formatting."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from clipper.render.subtitles import (
    LINGER_S,
    ass_color,
    ass_override_color,
    build_ass,
    build_srt,
    build_vtt,
    caption_texts,
    chunk_captions,
    fit_title,
    highlight_windows,
    max_chars,
    normalize_words,
    parse_ass,
    parsed_highlights,
    word_error_rate,
)
from clipper.schemas.edl import SubtitleStyle, SubtitleWord, TitleOverlay

ARIAL_BOLD = Path("C:/Windows/Fonts/arialbd.ttf")


@pytest.mark.parametrize(
    "title",
    [
        "Robots vs. humans in space: why astronaut Jessica Meir says both",
        "WHY HAIR GOES STRAIGHT UP IN ZERO-G, UNLIKE IN THE MOVIE GRAVITY",
        "Short title",
    ],
)
def test_titles_fit_the_safe_width_in_real_font_metrics(title: str) -> None:
    if not ARIAL_BOLD.is_file():
        pytest.skip("Arial Bold not available")
    image_font = pytest.importorskip("PIL.ImageFont")
    width, base_px = 1080 * 0.88, 96.0
    lines, px = fit_title(title, width, base_px)
    assert 1 <= len(lines) <= 3 and 0.6 * base_px <= px <= base_px
    assert " ".join(lines).replace("…", "") in title or lines[-1].endswith("…")
    font = image_font.truetype(str(ARIAL_BOLD), round(px))
    assert all(font.getlength(line) <= width for line in lines)
    if title == "Short title":
        assert lines == ["Short title"] and px == base_px


def test_unfittable_title_is_ellipsized_not_overflowing() -> None:
    lines, px = fit_title("Supercalifragilistic " * 12, 300, 60)
    assert len(lines) == 3 and lines[-1].endswith("…") and px == pytest.approx(36.0)


def words_from(
    text: str,
    start: float = 0.2,
    step: float = 0.35,
    speaker: str = "A",
    pauses: dict[int, float] | None = None,
) -> list[SubtitleWord]:
    out: list[SubtitleWord] = []
    t = start
    for i, tok in enumerate(text.split()):
        t += (pauses or {}).get(i, 0.0)
        out.append(
            SubtitleWord(
                text=tok,
                start=round(t, 3),
                end=round(t + 0.28, 3),
                speaker=speaker,
                source_word=100 + i,
            )
        )
        t += step
    return out


TEXT = (
    "So the first thing you notice up here is the silence. Then you look out the window "
    "and the whole planet is turning under you, slowly, like a giant clock."
)


def test_ass_colors_are_bgr_with_alpha() -> None:
    assert ass_color("#FFD400") == "&H0000D4FF"
    assert ass_color("#102030", alpha=0x80) == "&H80302010"
    assert ass_override_color("#FFD400") == "&H00D4FF&"
    with pytest.raises(ValueError):
        ass_color("yellow")


def test_chunking_respects_limits_and_keeps_every_word_in_order() -> None:
    style = SubtitleStyle(max_chars_per_line=20, max_lines=2, max_caption_s=2.6)
    words = words_from(TEXT)
    caps = chunk_captions(words, style, 1080, 1920, duration=30.0)
    limit = max_chars(style, 1080, 1920)
    assert [w.text for c in caps for w in c.words] == [w.text for w in words]
    for c in caps:
        assert len(c.lines) <= 2
        lines = c.line_texts()
        assert all(len(line) <= limit or " " not in line for line in lines)
        assert c.words[-1].end - c.words[0].start <= style.max_caption_s + 1e-9
        assert c.start == c.words[0].start  # never before its first word
        assert c.words[-1].end <= c.end <= c.words[-1].end + LINGER_S + 1e-9
    for a, b in itertools.pairwise(caps):
        assert a.end <= b.start + 1e-9
    # A sentence end is always a caption break.
    assert any(c.words[-1].text == "silence." for c in caps)


def test_chunking_breaks_on_speaker_change_and_long_pause() -> None:
    a = words_from("I think that is right", speaker="A")
    b = words_from("well I disagree", start=a[-1].end + 0.1, speaker="B")
    c = words_from("after a pause", start=b[-1].end + 1.5, speaker="B")
    caps = chunk_captions(
        [*a, *b, *c], SubtitleStyle(max_chars_per_line=40), 1920, 1080, duration=20.0
    )
    assert [c.text for c in caps] == ["I think that is right", "well I disagree", "after a pause"]
    assert {w.speaker for w in caps[1].words} == {"B"}


def test_no_orphan_word_before_sentence_end() -> None:
    words = words_from("Captions follow every spoken word.", step=0.5)
    caps = chunk_captions(
        words, SubtitleStyle(max_chars_per_line=17, max_caption_s=2.0), 360, 640, duration=10.0
    )
    assert all(len(c.words) >= 2 for c in caps)


def test_line_width_is_capped_by_pixel_estimate() -> None:
    big = SubtitleStyle(font_size=0.08, max_chars_per_line=40, uppercase=True)
    assert max_chars(big, 1080, 1920) < 40


def test_ass_highlight_windows_match_word_timing(tmp_path: Path) -> None:
    style = SubtitleStyle(uppercase=True)
    words = words_from(TEXT, pauses={11: 0.6})
    caps = chunk_captions(words, style, 1080, 1920, duration=30.0)
    title = TitleOverlay(text="Silence in orbit", duration=3.0)
    ass = build_ass(caps, style, 1080, 1920, title=title, duration=30.0)
    path = tmp_path / "c.ass"
    path.write_text(ass, encoding="utf-8")
    events = parse_ass(path)
    assert "PlayResX: 1080" in ass and "PlayResY: 1920" in ass
    hl = parsed_highlights(events)
    for k, (s, e) in enumerate(highlight_windows(words)):
        assert hl[k][0] == pytest.approx(s, abs=0.006)
        assert hl[k][1] == pytest.approx(e, abs=0.006)
    # Caption events never overlap each other (no libass collision shifting).
    cap_events = sorted((ev for ev in events if ev.style == "Caption"), key=lambda e: e.start)
    for a, b in itertools.pairwise(cap_events):
        assert a.end <= b.start + 1e-9
    assert all("\\pos(" in ev.text for ev in cap_events)
    assert normalize_words(" ".join(caption_texts(events))) == normalize_words(TEXT)
    assert all(ev.plain == ev.plain.upper() for ev in cap_events)
    titles = [ev for ev in events if ev.style == "Title"]
    assert len(titles) == 1 and titles[0].start == 0.0 and titles[0].end == 3.0
    assert "\\fad(" in titles[0].text


def test_highlight_never_overlaps_next_word() -> None:
    w = [
        SubtitleWord(text="a", start=0.0, end=0.5, source_word=0),
        SubtitleWord(text="b", start=0.4, end=0.8, source_word=1),
    ]
    assert highlight_windows(w) == [(0.0, 0.4), (0.4, 0.8)]


def test_srt_and_vtt_formatting() -> None:
    words = words_from("Hello there. General Kenobi!", start=3661.5)
    caps = chunk_captions(words, SubtitleStyle(), 1080, 1920, duration=4000.0)
    srt = build_srt(caps)
    vtt = build_vtt(caps)
    assert srt.startswith("1\n01:01:01,500 --> 01:01:02,130\nHello there.\n")
    assert "\n2\n" in srt
    assert vtt.startswith("WEBVTT\n\n01:01:01.500 --> 01:01:02.130\nHello there.\n")


def test_word_error_rate() -> None:
    assert word_error_rate(["a", "b", "c", "d"], ["a", "x", "c"]) == pytest.approx(0.5)
    assert word_error_rate([], []) == 0.0
    assert normalize_words("It's  ONE-two, three!") == ["it's", "one", "two", "three"]


def test_captions_move_to_the_seam_during_split_layouts(tmp_path: Path) -> None:
    style = SubtitleStyle(position="bottom")
    words = words_from(TEXT)
    caps = chunk_captions(words, style, 1080, 1920, duration=30.0)
    path = tmp_path / "c.ass"
    path.write_text(
        build_ass(caps, style, 1080, 1920, duration=30.0, center_spans=[(0.0, 3.0)]),
        encoding="utf-8",
    )
    events = [ev for ev in parse_ass(path) if ev.style == "Caption"]
    for ev in events:
        seam = "\\an5\\pos(540,960)" in ev.text
        bottom = "\\an2\\pos(540,1498)" in ev.text
        assert seam != bottom
    assert "\\an5\\pos(540,960)" in events[0].text
    assert "\\an2\\pos(540,1498)" in events[-1].text
