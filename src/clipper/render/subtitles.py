"""Captions: word chunking, styled ASS with word-synchronized highlight, SRT/VTT sidecars.

Timing rules (clip-relative seconds):
- a caption is shown from its first word's start until ``min(last word end + LINGER_S,
  next caption start)`` — visible through short gaps, never before its first word;
- the active word is colored with ``highlight_color`` exactly during
  ``[word.start, min(word.end, next word start))``;
- ASS events tile each caption on a centisecond grid so no two caption events overlap
  (no libass collision shifting) and every event carries ``\\pos``.

Highlight events are tagged in the ASS ``Name`` field (``c<caption>`` / ``c<caption>w<word>``)
so QA can re-derive highlight windows from the burned subtitle file.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from clipper.schemas.edl import SubtitleStyle, SubtitleWord, TitleOverlay

LINGER_S = 0.4
MANDATORY_PAUSE_S = 1.2
SOFT_PAUSE_S = 0.3
SAFE_MARGIN_X = 0.06
"""Horizontal safe area on each side, fraction of output width."""
CHAR_WIDTH = 0.52
"""Average glyph advance of bold sans text as a fraction of the ASS font size."""
CHAR_WIDTH_UPPER = 0.66
_ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "jr.", "sr.", "prof.", "etc."}
_SENTENCE_END = re.compile(r"[.!?…]+[\"')\]]*$")
_CLAUSE_END = re.compile(r"[,;:—–-]+[\"')\]]*$")
_NORM_RE = re.compile(r"[^\w']+", re.UNICODE)


# ---------------------------------------------------------------- colors / text


def ass_color(hex_rgb: str, alpha: int = 0) -> str:
    """'#RRGGBB' -> '&HAABBGGRR' (ASS stores blue-green-red; alpha 00 = opaque)."""
    value = hex_rgb.strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", value):
        raise ValueError(f"invalid color {hex_rgb!r}; expected #RRGGBB")
    r, g, b = value[0:2].upper(), value[2:4].upper(), value[4:6].upper()
    return f"&H{alpha:02X}{b}{g}{r}"


def ass_override_color(hex_rgb: str) -> str:
    """'#RRGGBB' -> '&HBBGGRR&' for ``\\1c`` override tags."""
    full = ass_color(hex_rgb)
    return f"&H{full[4:]}&"


def ass_time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    return _cs_time(cs)


def _cs_time(cs: int) -> str:
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def parse_ass_time(value: str) -> float:
    h, m, s = value.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _srt_time(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{milli:03d}"


def clean_word(text: str) -> str:
    return " ".join(text.split())


def _escape(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")")


def normalize_words(text: str) -> list[str]:
    """Lowercase alphanumeric tokens for accuracy / WER comparisons."""
    return [t for t in _NORM_RE.sub(" ", text.lower().replace("’", "'")).split() if t.strip("'")]


def word_error_rate(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    """Levenshtein word distance / reference length (O(n*m) on a short clip)."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    prev = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        cur = [i] + [0] * len(hypothesis)
        for j, h in enumerate(hypothesis, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(reference)


# ---------------------------------------------------------------- chunking


@dataclass
class Caption:
    words: list[SubtitleWord]
    first: int
    """Index of ``words[0]`` in the clip's (sanitized) word list."""
    lines: list[list[int]]
    """Per line: indices into ``words``."""
    start: float
    end: float

    @property
    def speaker(self) -> str | None:
        return self.words[0].speaker if self.words else None

    def line_texts(self, uppercase: bool = False) -> list[str]:
        out = [" ".join(clean_word(self.words[i].text) for i in line) for line in self.lines]
        return [t.upper() for t in out] if uppercase else out

    @property
    def text(self) -> str:
        return " ".join(clean_word(w.text) for w in self.words)


def sanitize_words(words: Sequence[SubtitleWord], duration: float) -> list[SubtitleWord]:
    """Sorted, non-empty words clamped into [0, duration] with end >= start."""
    out: list[SubtitleWord] = []
    for w in sorted(words, key=lambda x: (x.start, x.end)):
        text = clean_word(w.text)
        if not text:
            continue
        s = min(max(0.0, w.start), duration)
        e = min(max(s, w.end), duration)
        out.append(w.model_copy(update={"text": text, "start": s, "end": e}))
    return out


def max_chars(style: SubtitleStyle, out_w: int, out_h: int) -> int:
    """Characters per line: style limit, further limited by the estimated pixel width."""
    font_px = style.font_size * out_h
    per_char = font_px * (CHAR_WIDTH_UPPER if style.uppercase else CHAR_WIDTH)
    by_width = int((out_w * (1 - 2 * SAFE_MARGIN_X)) // max(1.0, per_char))
    return max(6, min(style.max_chars_per_line, by_width))


def _line_count(lengths: Sequence[int], limit: int) -> int:
    lines, cur = 0, -1
    for n in lengths:
        if cur < 0:
            lines, cur = lines + 1, n
        elif cur + 1 + n <= limit:
            cur += 1 + n
        else:
            lines, cur = lines + 1, n
    return lines


def balance_lines(words: Sequence[str], limit: int, max_lines: int) -> list[list[int]]:
    """Split into the minimal number of lines, balancing line lengths (prefer punctuation)."""
    n = len(words)
    lengths = [len(w) for w in words]
    target = min(max(1, _line_count(lengths, limit)), max(1, max_lines), n)
    best: tuple[float, list[list[int]]] | None = None

    def width(a: int, b: int) -> int:
        return sum(lengths[a:b]) + (b - a - 1)

    def search(pos: int, remaining: int, acc: list[list[int]]) -> None:
        nonlocal best
        if remaining == 1:
            lines = [*acc, list(range(pos, n))]
            widths = [width(line[0], line[-1] + 1) for line in lines]
            over = sum(max(0, w - limit) for w in widths)
            cost = over * 1000 + max(widths) * 10 + sum(w * w for w in widths) / 100
            for line in lines[:-1]:
                if not _CLAUSE_END.search(words[line[-1]]) and not _SENTENCE_END.search(
                    words[line[-1]]
                ):
                    cost += 3
            if best is None or cost < best[0]:
                best = (cost, lines)
            return
        for cut in range(pos + 1, n - remaining + 2):
            search(cut, remaining - 1, [*acc, list(range(pos, cut))])

    search(0, target, [])
    assert best is not None
    return best[1]


def _sentence_end(text: str) -> bool:
    return bool(_SENTENCE_END.search(text)) and text.lower() not in _ABBREVIATIONS


def _break_score(words: Sequence[SubtitleWord], i: int) -> float:
    """Desirability of a caption break after ``words[i]``."""
    if i + 1 >= len(words):
        return 10.0
    w, nxt = words[i], words[i + 1]
    gap = nxt.start - w.end
    score = 0.0
    if _sentence_end(w.text):
        score += 3.0
    elif _CLAUSE_END.search(w.text):
        score += 2.0
    if gap > SOFT_PAUSE_S:
        score += 1.5 + min(gap, 1.0)
    return score


def _mandatory_break(words: Sequence[SubtitleWord], i: int) -> bool:
    """Break required between ``words[i]`` and ``words[i + 1]``."""
    a, b = words[i], words[i + 1]
    if a.speaker and b.speaker and a.speaker != b.speaker:
        return True
    return b.start - a.end > MANDATORY_PAUSE_S or _sentence_end(a.text)


def chunk_captions(
    words: Sequence[SubtitleWord], style: SubtitleStyle, out_w: int, out_h: int, duration: float
) -> list[Caption]:
    ws = sanitize_words(words, duration)
    limit = max_chars(style, out_w, out_h)
    max_lines = max(1, style.max_lines)
    groups: list[tuple[int, int]] = []
    i = 0
    n = len(ws)
    while i < n:
        end = i + 1
        candidates: list[int] = [end]
        j = i + 1
        while j < n:
            if _mandatory_break(ws, j - 1):
                break
            nxt = j + 1
            lengths = [len(w.text) for w in ws[i:nxt]]
            if _line_count(lengths, limit) > max_lines:
                break
            if ws[nxt - 1].end - ws[i].start > style.max_caption_s:
                break
            end = nxt
            candidates.append(end)
            j += 1
        if end < n and len(candidates) > 1 and not _mandatory_break(ws, end - 1):
            total = max(1, limit * max_lines)
            stop = end
            while stop < n and not _mandatory_break(ws, stop - 1):
                stop += 1

            def value(c: int, start: int = i, total: int = total, stop: int = stop) -> float:
                chars = sum(len(w.text) + 1 for w in ws[start:c])
                rest = sum(len(w.text) + 1 for w in ws[c:stop])
                # Avoid stranding one or two words before the next sentence/speaker break.
                orphan = 4.0 if 0 < stop - c <= 2 and rest < 0.5 * limit else 0.0
                return (
                    2.0 * _break_score(ws, c - 1)
                    + 1.5 * min(1.0, chars / total)
                    - orphan
                    + c * 1e-6
                )

            end = max(candidates, key=value)
        groups.append((i, end))
        i = end
    captions: list[Caption] = []
    for k, (a, b) in enumerate(groups):
        cw = ws[a:b]
        lines = balance_lines([w.text for w in cw], limit, max_lines)
        nxt_start = ws[groups[k + 1][0]].start if k + 1 < len(groups) else duration
        end_t = min(cw[-1].end + LINGER_S, nxt_start, duration)
        captions.append(
            Caption(words=cw, first=a, lines=lines, start=cw[0].start, end=max(end_t, cw[-1].end))
        )
    return captions


def highlight_windows(words: Sequence[SubtitleWord]) -> list[tuple[float, float]]:
    """Expected highlight window per (sanitized, sorted) word."""
    out: list[tuple[float, float]] = []
    for k, w in enumerate(words):
        end = w.end
        if k + 1 < len(words):
            end = min(end, max(w.start, words[k + 1].start))
        out.append((w.start, end))
    return out


# ---------------------------------------------------------------- ASS


STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
    "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
    "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
)
EVENT_FORMAT = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"


def _style_line(
    name: str,
    font: str,
    size: float,
    primary: str,
    outline_color: str,
    back: str | None,
    bold: bool,
    outline: float,
    shadow: float,
    align: int,
    margin_x: int,
) -> str:
    if back:
        border_style, outline_c, back_c, outline_w = (
            3,
            ass_color(back),
            ass_color(back),
            max(outline, size * 0.18),
        )
    else:
        border_style, outline_c, back_c, outline_w = (
            1,
            ass_color(outline_color),
            ass_color("#000000", 0x80),
            outline,
        )
    return (
        f"Style: {name},{font},{size:.1f},{ass_color(primary)},{ass_color(primary)},"
        f"{outline_c},{back_c},{-1 if bold else 0},0,0,0,100,100,0,0,{border_style},"
        f"{outline_w:.1f},{shadow:.1f},{align},{margin_x},{margin_x},0,1"
    )


TITLE_MIN_SCALE = 0.6
TITLE_SAFETY = 1.08
"""Headroom over the estimate: fonts other than Arial Bold, kerning, the opaque box border."""


def text_width_em(text: str) -> float:
    """Estimated advance of ``text`` in ems (bold sans; Arial Bold class averages measured:
    upper 0.69, lower 0.54, digit 0.56, space 0.28, punctuation 0.35)."""
    total = 0.0
    for ch in text:
        if ch == " ":
            total += 0.28
        elif ch.isupper():
            total += 0.69
        elif ch.isdigit():
            total += 0.56
        elif ch.isalpha():
            total += 0.54
        else:
            total += 0.35
    return total * TITLE_SAFETY


def _wrap_to_width(words: Sequence[str], max_em: float) -> list[str]:
    lines: list[str] = []
    cur = ""
    for w in words:
        candidate = f"{cur} {w}" if cur else w
        if cur and text_width_em(candidate) > max_em:
            lines.append(cur)
            cur = w
        else:
            cur = candidate
    if cur:
        lines.append(cur)
    return lines


def _ellipsize(line: str, max_em: float) -> str:
    while line and text_width_em(line + "…") > max_em:
        line = line.rsplit(" ", 1)[0] if " " in line else line[:-1]
    return line + "…"


def fit_title(
    text: str, width: float, font_px: float, max_lines: int = 3
) -> tuple[list[str], float]:
    """Wrap ``text`` into <= ``max_lines`` lines that fit ``width`` pixels, shrinking the font
    (down to 60%) before resorting to an ellipsis on the last line. Returns (lines, font px)."""
    words = text.split()
    scale = 1.0
    while True:
        px = font_px * scale
        max_em = width / px
        lines = _wrap_to_width(words, max_em)
        fits = len(lines) <= max_lines and all(text_width_em(ln) <= max_em for ln in lines)
        if fits or scale <= TITLE_MIN_SCALE + 1e-9:
            break
        scale = max(TITLE_MIN_SCALE, scale - 0.05)
    if not fits:
        lines = lines[:max_lines]
        lines[-1] = _ellipsize(lines[-1], max_em)
    return lines, px


def build_ass(
    captions: Sequence[Caption],
    style: SubtitleStyle,
    out_w: int,
    out_h: int,
    *,
    title: TitleOverlay | None = None,
    duration: float,
    speaker_names: dict[str, str] | None = None,
    center_spans: Sequence[tuple[float, float]] = (),
) -> str:
    """ASS script. Captions overlapping ``center_spans`` (split layouts) sit on the seam in
    the middle of the frame instead of covering the lower panel's face."""
    font_px = style.font_size * out_h
    margin_x = round(out_w * SAFE_MARGIN_X)
    lines = [
        "[Script Info]",
        "; generated by ai-video-clipper",
        "ScriptType: v4.00+",
        f"PlayResX: {out_w}",
        f"PlayResY: {out_h}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        STYLE_FORMAT,
        _style_line(
            "Caption",
            style.font,
            font_px,
            style.primary_color,
            style.outline_color,
            style.back_color,
            style.bold,
            style.outline * font_px,
            style.shadow * font_px,
            2,
            margin_x,
        ),
        _style_line(
            "Label",
            style.font,
            font_px * 0.6,
            style.highlight_color,
            style.outline_color,
            style.back_color,
            True,
            style.outline * font_px * 0.6,
            0.0,
            2,
            margin_x,
        ),
    ]
    if title is not None:
        tpx = title.font_size * out_h
        lines.append(
            _style_line(
                "Title",
                title.font,
                tpx,
                title.primary_color,
                "#000000",
                title.back_color,
                True,
                tpx * 0.06,
                0.0,
                8,
                margin_x,
            )
        )
    lines += ["", "[Events]", EVENT_FORMAT]
    events: list[str] = []
    x = out_w // 2
    if style.position == "bottom":
        an, y = 2, round(out_h * (1 - style.margin_v))
    elif style.position == "top":
        an, y = 8, round(out_h * style.margin_v)
    else:
        an, y = 5, out_h // 2
    hl = ass_override_color(style.highlight_color)
    base = ass_override_color(style.primary_color)
    all_words = [w for c in captions for w in c.words]
    windows = highlight_windows(all_words)
    dur_cs = round(duration * 100)
    if style.enabled:
        for ci, cap in enumerate(captions):
            cap_lines = cap.line_texts(style.uppercase)
            texts = [
                [
                    _escape(t.upper() if style.uppercase else t)
                    for t in (clean_word(cap.words[i].text) for i in line)
                ]
                for line in cap.lines
            ]
            start_cs = round(cap.start * 100)
            end_cs = min(dur_cs, round(cap.end * 100))
            # Centisecond boundaries: caption start/end + each word's highlight window.
            marks = {start_cs, end_cs}
            spans: list[tuple[int, int, int]] = []
            if style.word_highlight:
                for k in range(len(cap.words)):
                    ws, we = windows[cap.first + k]
                    a, b = max(start_cs, round(ws * 100)), min(end_cs, round(we * 100))
                    if b > a:
                        spans.append((a, b, k))
                        marks.update((a, b))
            ordered = sorted(marks)
            centered = any(min(cap.end, e) - max(cap.start, s) > 0 for s, e in center_spans)
            c_an, c_y = (5, out_h // 2) if centered else (an, y)
            pos = f"\\an{c_an}\\pos({x},{c_y})"
            for a, b in itertools.pairwise(ordered):
                if b <= a:
                    continue
                active = next((k for s, e, k in spans if s <= a and b <= e), None)
                body = _caption_text(texts, cap.lines, active, hl, base)
                name = f"c{ci}" if active is None else f"c{ci}w{cap.first + active}"
                events.append(
                    f"Dialogue: 0,{_cs_time(a)},{_cs_time(b)},Caption,{name},0,0,0,,{{{pos}}}{body}"
                )
            label = (speaker_names or {}).get(cap.speaker or "")
            if label:
                n_lines = len(cap_lines)
                if c_an == 2:
                    ly = c_y - round(n_lines * font_px * 1.05 + font_px * 0.15)
                elif c_an == 8:
                    ly = c_y + round(n_lines * font_px * 1.05 + font_px * 0.7)
                else:
                    ly = c_y - round(n_lines * font_px * 0.55 + font_px * 0.15)
                events.append(
                    f"Dialogue: 1,{_cs_time(start_cs)},{_cs_time(end_cs)},Label,label{ci},"
                    f"0,0,0,,{{\\an2\\pos({x},{ly})}}{_escape(label.upper())}"
                )
    if title is not None and title.text.strip():
        avail = out_w * (1 - 2 * SAFE_MARGIN_X)
        title_lines, fitted_px = fit_title(title.text.strip(), avail, title.font_size * out_h)
        ttext = "\\N".join(_escape(t) for t in title_lines)
        size_tag = f"\\fs{fitted_px:.1f}" if fitted_px < title.font_size * out_h - 0.05 else ""
        ts = round(max(0.0, title.start) * 100)
        te = min(dur_cs, round((title.start + title.duration) * 100))
        if te > ts:
            if title.position == "top":
                tpos = f"\\an8\\pos({x},{round(out_h * 0.07)})"
            else:
                tpos = f"\\an5\\pos({x},{round(out_h * 0.42)})"
            events.append(
                f"Dialogue: 2,{_cs_time(ts)},{_cs_time(te)},Title,title,0,0,0,,"
                f"{{{tpos}{size_tag}\\fad(250,300)}}{ttext}"
            )
    return "\n".join(lines + events) + "\n"


def _caption_text(
    texts: list[list[str]], line_idx: list[list[int]], active: int | None, hl: str, base: str
) -> str:
    out_lines: list[str] = []
    for words, idxs in zip(texts, line_idx, strict=True):
        parts = []
        for word, k in zip(words, idxs, strict=True):
            parts.append(f"{{\\1c{hl}}}{word}{{\\1c{base}}}" if k == active else word)
        out_lines.append(" ".join(parts))
    return "\\N".join(out_lines)


# ---------------------------------------------------------------- sidecars


def build_srt(captions: Sequence[Caption]) -> str:
    blocks = []
    for i, cap in enumerate(captions, 1):
        text = "\n".join(cap.line_texts())
        start, end = cap.words[0].start, max(cap.words[-1].end, cap.words[0].start + 0.001)
        blocks.append(f"{i}\n{_srt_time(start, ',')} --> {_srt_time(end, ',')}\n{text}\n")
    return "\n".join(blocks)


def build_vtt(captions: Sequence[Caption]) -> str:
    blocks = ["WEBVTT", ""]
    for cap in captions:
        text = "\n".join(cap.line_texts())
        start, end = cap.words[0].start, max(cap.words[-1].end, cap.words[0].start + 0.001)
        blocks.append(f"{_srt_time(start, '.')} --> {_srt_time(end, '.')}\n{text}\n")
    return "\n".join(blocks)


# ---------------------------------------------------------------- parsing (QA)


@dataclass(frozen=True)
class AssEvent:
    start: float
    end: float
    style: str
    name: str
    text: str

    @property
    def plain(self) -> str:
        """Text without override tags, line breaks as spaces."""
        return re.sub(r"\{[^}]*\}", "", self.text).replace("\\N", " ").replace("\\n", " ")


def parse_ass(path: Path) -> list[AssEvent]:
    events: list[AssEvent] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line[len("Dialogue:") :].split(",", 9)
        if len(parts) < 10:
            continue
        events.append(
            AssEvent(
                start=parse_ass_time(parts[1]),
                end=parse_ass_time(parts[2]),
                style=parts[3].strip(),
                name=parts[4].strip(),
                text=parts[9],
            )
        )
    return events


def caption_texts(events: Sequence[AssEvent]) -> list[str]:
    """One plain text per caption, in order (from ``c<i>`` / ``c<i>w<k>`` events)."""
    seen: dict[int, str] = {}
    for ev in events:
        m = re.fullmatch(r"c(\d+)(?:w\d+)?", ev.name)
        if ev.style == "Caption" and m and int(m.group(1)) not in seen:
            seen[int(m.group(1))] = ev.plain
    return [seen[k] for k in sorted(seen)]


def parsed_highlights(events: Sequence[AssEvent]) -> dict[int, tuple[float, float]]:
    """Word index -> (first highlight start, last highlight end) from the ASS events."""
    out: dict[int, tuple[float, float]] = {}
    for ev in events:
        m = re.fullmatch(r"c\d+w(\d+)", ev.name)
        if ev.style != "Caption" or not m:
            continue
        k = int(m.group(1))
        if k in out:
            out[k] = (min(out[k][0], ev.start), max(out[k][1], ev.end))
        else:
            out[k] = (ev.start, ev.end)
    return out


def frame_tolerance(fps: float) -> float:
    return 1.0 / fps if fps > 0 and math.isfinite(fps) else 0.04
