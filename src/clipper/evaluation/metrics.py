"""Benchmark metric primitives: reference transcript parsing and temporal clip matching.
(Word normalization and WER are shared with QA: ``clipper.render.subtitles``.)"""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from pathlib import Path

from clipper.render.subtitles import word_error_rate
from clipper.schemas.common import iou

_CAPTION_TAG_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]+>|>>")
"""Non-speech caption markup: [laughter], (music), <i>, '>>' speaker-change markers."""


def read_reference_text(path: Path) -> str:
    """Spoken text from .srt/.vtt/.txt: cue numbers, timestamps and caption markup removed."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    if path.suffix.lower() in {".srt", ".vtt"}:
        lines = []
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.isdigit() or "-->" in s or s.upper().startswith("WEBVTT"):
                continue
            lines.append(s)
        raw = " ".join(lines)
    return _CAPTION_TAG_RE.sub(" ", raw)


def corpus_wer(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    """WER for whole-video transcripts in near-linear time: anchor on difflib's matching
    blocks and run the exact Levenshtein DP only inside the differing regions. The result is
    an upper bound of the exact WER (it costs one valid alignment); on the 21-min sample it was
    0.1488 vs 0.1479 exact, 58x faster."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    matcher = difflib.SequenceMatcher(None, reference, hypothesis, autojunk=False)
    errors = 0.0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        ref_block, hyp_block = reference[i1:i2], hypothesis[j1:j2]
        errors += (
            word_error_rate(ref_block, hyp_block) * len(ref_block) if ref_block else len(hyp_block)
        )
    return errors / len(reference)


def match_clips(
    predicted: Sequence[tuple[float, float]],
    reference: Sequence[tuple[float, float]],
    min_iou: float,
) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by temporal IoU (pred index, ref index, iou)."""
    pairs = sorted(
        (
            (iou(p0, p1, r0, r1), i, j)
            for i, (p0, p1) in enumerate(predicted)
            for j, (r0, r1) in enumerate(reference)
        ),
        reverse=True,
    )
    used_p: set[int] = set()
    used_r: set[int] = set()
    out = []
    for score, i, j in pairs:
        if score < min_iou:
            break
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        out.append((i, j, score))
    return out
