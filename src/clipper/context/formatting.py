"""Compact, evidence-referenced transcript rendering for prompts.

Format (one sentence per line, ids are Layer-1 sentence indices):
    ¶ S1 @12:03.4
    [118] Sentence text...
    [119] Next sentence...
Speaker + timestamp headers appear only at paragraph starts, which keeps prompts small
while every statement stays traceable to the source timeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from clipper.schemas.common import fmt_ts
from clipper.schemas.context import Paragraph, Sentence


def speaker_alias(label: str | None, names: Mapping[str, str] | None = None) -> str:
    if label is None:
        return "?"
    if names and label in names:
        return names[label]
    if label.startswith("SPEAKER_"):
        return "S" + str(int(label.split("_")[-1]))
    return label


def render_sentences(
    sentences: Sequence[Sentence],
    start: int,
    end: int,
    *,
    paragraph_starts: set[int] | None = None,
    names: Mapping[str, str] | None = None,
    markers: Mapping[int, str] | None = None,
    max_chars_per_sentence: int | None = None,
) -> str:
    """Render sentences ``[start, end)``; ``markers`` inserts labeled lines before indices."""
    lines: list[str] = []
    prev_speaker: str | None = "<none>"
    for i in range(max(0, start), min(end, len(sentences))):
        s = sentences[i]
        if markers and i in markers:
            lines.append(markers[i])
        new_par = (paragraph_starts is not None and i in paragraph_starts) or i == start
        if new_par or s.speaker != prev_speaker:
            lines.append(f"¶ {speaker_alias(s.speaker, names)} @{fmt_ts(s.start)}")
        text = s.text
        if max_chars_per_sentence and len(text) > max_chars_per_sentence:
            text = text[: max_chars_per_sentence - 1] + "…"
        lines.append(f"[{s.i}] {text}")
        prev_speaker = s.speaker
    if markers and end in markers:
        lines.append(markers[end])
    return "\n".join(lines)


def paragraph_starts(paragraphs: Sequence[Paragraph]) -> set[int]:
    return {p.sentence_start for p in paragraphs}
