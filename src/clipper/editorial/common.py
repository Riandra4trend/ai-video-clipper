"""Shared helpers for editorial stages: evidence loading, boundary snapping, profile slices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from clipper.context.retrieval import EvidenceIndex
from clipper.pipeline.stage import RunContext, StageOutput
from clipper.schemas.audio import AudioAnalysis
from clipper.schemas.context import EditorialProfile, GlobalContext, Sentence, StructuredContext
from clipper.schemas.visual import SceneAnalysis, VisualAnalysis

EVIDENCE_DEPS = ("structure", "semantic", "scenes", "audio", "visual")


def load_index(ctx: RunContext, inputs: Mapping[str, StageOutput]) -> EvidenceIndex:
    return EvidenceIndex(
        inputs["structure"].load("structure.json", StructuredContext),
        inputs["semantic"].load("global.json", GlobalContext),
        inputs["scenes"].load("scenes.json", SceneAnalysis),
        inputs["audio"].load("audio_analysis.json", AudioAnalysis),
        inputs["visual"].load("visual.json", VisualAnalysis),
        ctx.cfg.profile.speaker_names,
    )


def profile_slice(profile: EditorialProfile, *fields: str) -> dict[str, Any]:
    """Only the profile fields a stage depends on (keeps fingerprints narrow)."""
    data = profile.model_dump(mode="json")
    return {f: data[f] for f in fields}


def clamp_range(start: int, end_inclusive: int, lo: int, hi: int) -> tuple[int, int]:
    """Inclusive LLM range -> valid half-open range inside [lo, hi)."""
    s = max(lo, min(start, hi - 1))
    e = max(s, min(end_inclusive, hi - 1))
    return s, e + 1


def span_text(sentences: Sequence[Sentence], s0: int, s1: int) -> str:
    return " ".join(s.text for s in sentences[s0:s1])


COMPLETE_GAP_S = 1.2
"""Sentences separated by less silence than this (and no terminal punctuation) are one
utterance that the structure layer split (speaker flip, ASR segment break, length limit)."""


def starts_inside_utterance(sents: Sequence[Sentence], s0: int) -> bool:
    return (
        s0 > 0
        and not sents[s0 - 1].terminal
        and sents[s0].start - sents[s0 - 1].end < COMPLETE_GAP_S
    )


def ends_inside_utterance(sents: Sequence[Sentence], s1: int) -> bool:
    return (
        s1 < len(sents)
        and not sents[s1 - 1].terminal
        and sents[s1].start - sents[s1 - 1].end < COMPLETE_GAP_S
    )


def complete_sentence_span(
    sents: Sequence[Sentence], s0: int, s1: int, max_steps: int = 2
) -> tuple[int, int]:
    """Extend half-open ``[s0, s1)`` so it neither starts nor ends inside an unfinished
    utterance; at most ``max_steps`` sentences per side (targeted boundary repair)."""
    steps = 0
    while steps < max_steps and starts_inside_utterance(sents, s0):
        s0 -= 1
        steps += 1
    steps = 0
    while steps < max_steps and ends_inside_utterance(sents, s1):
        s1 += 1
        steps += 1
    return s0, s1
