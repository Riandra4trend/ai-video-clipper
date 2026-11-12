"""Layer 2: semantic map of the whole video (topics, narrative units, highlights, roles).

LLM mode: the compact transcript is sent once (or in a few chunks + one merge call for very
long videos). The map is profile-agnostic so editorial changes never re-run it.
Heuristic mode (no LLM): lexical topics, question/answer units and cue-based highlights.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clipper.context.formatting import paragraph_starts, render_sentences, speaker_alias
from clipper.context.structure import main_speakers
from clipper.context.text import hook_cue_score
from clipper.editorial.llm_models import GlobalMapAnswer, GlobalSummaryAnswer
from clipper.editorial.prompts import (
    GLOBAL_MAP,
    GLOBAL_MERGE,
    PROMPT_VERSION,
    SYSTEM_EDITOR,
    language_name,
)
from clipper.errors import ConfigError
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.common import fmt_ts
from clipper.schemas.context import (
    GlobalContext,
    HighlightHint,
    NarrativeUnit,
    SemanticTopic,
    SpeakerRole,
    StructuredContext,
)
from clipper.storage.io import write_model

log = logging.getLogger(__name__)
GLOBAL_FILE = "global.json"


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def resolve_mode(ctx: RunContext) -> str:
    mode = ctx.cfg.semantic.mode
    if mode == "auto":
        return "llm" if ctx.engine.is_llm else "heuristic"
    if mode == "llm" and not ctx.engine.is_llm:
        raise ConfigError("semantic.mode=llm requires an LLM reasoning backend")
    return mode


def video_meta(ctx: RunContext, structure: StructuredContext) -> str:
    src = ctx.source
    title = src.user_metadata.get("title") or src.tags.get("title") or Path(src.path).stem
    main = main_speakers(structure.speakers)
    minor = len(structure.speakers) - len(main)
    reliability = (
        "labels look consistent"
        if structure.diarization_reliable
        else "labels look unreliable: treat them as rough hints"
    )
    speakers = ", ".join(f"{speaker_alias(s.label)} ({s.talk_time / 60:.1f} min)" for s in main)
    if minor:
        speakers += f"; {minor} minor label(s) with brief speech"
    parts = [
        f"Video: {title!s}",
        f"Duration: {fmt_ts(src.duration)}",
        f"Language: {language_name(structure.language)}",
        f"Speakers (auto-diarized, {reliability}): {speakers or 'unknown'}",
    ]
    for key in ("description", "guests", "host", "channel"):
        if src.user_metadata.get(key):
            parts.append(f"{key.capitalize()}: {src.user_metadata[key]}")
    return "\n".join(parts)


def chunk_ranges(structure: StructuredContext, max_chars: int) -> list[tuple[int, int]]:
    """Split sentences into contiguous chunks at paragraph starts, each <= ~max_chars."""
    sentences = structure.sentences
    starts = sorted(paragraph_starts(structure.paragraphs) | {0})
    chunks: list[tuple[int, int]] = []
    begin = 0
    size = 0
    for i, s in enumerate(sentences):
        size += len(s.text) + 8
        if size >= max_chars and i + 1 < len(sentences):
            cut = max((p for p in starts if begin < p <= i + 1), default=i + 1)
            chunks.append((begin, cut))
            begin = cut
            size = sum(len(x.text) + 8 for x in sentences[begin : i + 1])
    chunks.append((begin, len(sentences)))
    return [c for c in chunks if c[1] > c[0]]


def _validate_map(answer: GlobalMapAnswer, lo: int, hi: int) -> list[str]:
    errors: list[str] = []

    def check(kind: str, a: int, b: int) -> None:
        if not (lo <= a <= b < hi):
            errors.append(f"{kind} range [{a}, {b}] outside sentences {lo}-{hi - 1} or reversed")

    if not answer.topics:
        errors.append("topics must not be empty")
    for t in answer.topics:
        check(f"topic '{t.title}'", t.start_sentence, t.end_sentence)
    refs = [u.ref for u in answer.units]
    if len(set(refs)) != len(refs):
        errors.append("unit refs must be unique")
    for u in answer.units:
        check(f"unit {u.ref}", u.start_sentence, u.end_sentence)
    for h in answer.highlights:
        check("highlight", h.start_sentence, h.end_sentence)
    return errors[:15]


def _units_from_answer(answer: GlobalMapAnswer, prefix: str) -> list[NarrativeUnit]:
    known = {u.ref for u in answer.units}
    units = []
    for u in answer.units:
        units.append(
            NarrativeUnit(
                id=f"{prefix}{u.ref}",
                kind=u.kind,
                sentence_start=u.start_sentence,
                sentence_end=u.end_sentence + 1,
                summary=u.summary.strip(),
                importance=clamp01(u.importance),
                depends_on=[f"{prefix}{r}" for r in u.depends_on if r in known and r != u.ref],
                pays_off=[f"{prefix}{r}" for r in u.pays_off if r in known and r != u.ref],
                standalone=u.standalone,
            )
        )
    return units


def _roles(speakers: Sequence[Any]) -> list[SpeakerRole]:
    out: dict[str, SpeakerRole] = {}
    for s in speakers:
        out.setdefault(s.label, SpeakerRole(label=s.label, role=s.role, name=s.name or None))
    return list(out.values())


def llm_global_map(ctx: RunContext, structure: StructuredContext) -> GlobalContext:
    engine = ctx.engine
    sentences = structure.sentences
    meta = video_meta(ctx, structure)
    language = language_name(structure.language)
    par_starts = paragraph_starts(structure.paragraphs)
    chunks = chunk_ranges(structure, ctx.cfg.semantic.max_chunk_chars)
    names = {s.label: speaker_alias(s.label) for s in structure.speakers}

    def run_chunk(index: int) -> GlobalMapAnswer:
        lo, hi = chunks[index]
        minutes = (sentences[hi - 1].end - sentences[lo].start) / 60
        note = (
            f"This is part {index + 1} of {len(chunks)} (sentences {lo}-{hi - 1}); only "
            "reference sentences in this range.\n"
            if len(chunks) > 1
            else ""
        )
        prompt = GLOBAL_MAP.format(
            meta=meta,
            chunk_note=note,
            n_highlights=f"{max(4, min(20, round(minutes / 1.5)))}",
            language=language,
            n_sentences=hi - lo,
            transcript=render_sentences(
                sentences, lo, hi, paragraph_starts=par_starts, names=names
            ),
        )
        result = engine.call(
            "global_map",
            SYSTEM_EDITOR,
            prompt,
            GlobalMapAnswer,
            validate=lambda a: _validate_map(a, lo, hi),
        )
        return result.value

    answers = engine.map(run_chunk, list(range(len(chunks))))
    topics: list[SemanticTopic] = []
    units: list[NarrativeUnit] = []
    highlights: list[HighlightHint] = []
    for idx, ans in enumerate(answers):
        prefix = f"p{idx + 1}" if len(chunks) > 1 else ""
        for t in sorted(ans.topics, key=lambda t: t.start_sentence):
            topics.append(
                SemanticTopic(
                    id=f"T{len(topics) + 1}",
                    title=t.title.strip(),
                    sentence_start=t.start_sentence,
                    sentence_end=t.end_sentence + 1,
                    summary=t.summary.strip(),
                    subtopics=t.subtopics,
                    importance=clamp01(t.importance),
                )
            )
        units.extend(_units_from_answer(ans, prefix))
        highlights.extend(
            HighlightHint(
                sentence_start=h.start_sentence,
                sentence_end=h.end_sentence + 1,
                reason=h.reason.strip(),
                strength=clamp01(h.strength),
            )
            for h in ans.highlights
        )
    if len(answers) == 1:
        head = answers[0]
        summary, main_topics, structure_text = head.summary, head.main_topics, head.structure
        content_type, roles = head.content_type, _roles(head.speakers)
    else:
        outline = "\n".join(
            f'{t.id} "{t.title}" (sentences {t.sentence_start}-{t.sentence_end - 1})'
            for t in topics
        )
        merged = engine.call(
            "global_merge",
            SYSTEM_EDITOR,
            GLOBAL_MERGE.format(
                n_chunks=len(chunks),
                meta=meta,
                summaries="\n".join(f"{i + 1}. {a.summary}" for i, a in enumerate(answers)),
                outline=outline,
                speakers="\n".join(f"{s.label}: {s.role}" for a in answers for s in a.speakers),
                language=language,
            ),
            GlobalSummaryAnswer,
        ).value
        summary, main_topics, structure_text = merged.summary, merged.main_topics, merged.structure
        content_type, roles = merged.content_type, _roles(merged.speakers)
    alias_to_label = {v: k for k, v in names.items()}
    roles = [r.model_copy(update={"label": alias_to_label.get(r.label, r.label)}) for r in roles]
    return GlobalContext(
        source="llm",
        backend=engine.backend_name,
        model=engine.model_for("global_map"),
        content_type=content_type,
        summary=summary.strip(),
        main_topics=main_topics,
        structure=structure_text.strip(),
        topics=topics,
        units=units,
        highlights=highlights,
        speakers=roles,
        chunks=len(chunks),
    )


def heuristic_global_map(structure: StructuredContext) -> GlobalContext:
    sentences = structure.sentences
    topics = [
        SemanticTopic(
            id=f"T{i + 1}",
            title=" / ".join(t.keywords[:3]) or f"Segment {i + 1}",
            sentence_start=t.sentence_start,
            sentence_end=t.sentence_end,
            summary=sentences[t.sentence_start].text[:200],
            subtopics=t.keywords[3:6],
            importance=0.5,
        )
        for i, t in enumerate(structure.topics)
    ]
    units: list[NarrativeUnit] = []
    i = 0
    while i < len(sentences):
        s = sentences[i]
        if s.is_question and s.speaker is not None:
            j = i + 1
            while j < len(sentences) and sentences[j].speaker == s.speaker:
                j += 1
            k = j
            while (
                k < len(sentences) and sentences[k].speaker == sentences[j].speaker and k - j < 12
            ):
                k += 1
            if j < len(sentences) and k - j >= 2:
                q_id, a_id = f"u{len(units) + 1}", f"u{len(units) + 2}"
                units.append(
                    NarrativeUnit(
                        id=q_id,
                        kind="question",
                        sentence_start=i,
                        sentence_end=j,
                        summary=s.text[:160],
                        importance=0.4,
                        standalone=False,
                    )
                )
                units.append(
                    NarrativeUnit(
                        id=a_id,
                        kind="answer",
                        sentence_start=j,
                        sentence_end=k,
                        summary=sentences[j].text[:160],
                        importance=0.5,
                        depends_on=[q_id],
                        standalone=False,
                    )
                )
                i = k
                continue
        i += 1
    scored = sorted(
        ((hook_cue_score(s.text) + 0.15 * len(s.events), s.i) for s in sentences),
        reverse=True,
    )
    highlights: list[HighlightHint] = []
    taken: set[int] = set()
    for score, idx in scored:
        if len(highlights) >= 12 or score < 0.35:
            break
        if any(abs(idx - t) < 6 for t in taken):
            continue
        end = idx + 1
        while (
            end < len(sentences)
            and end - idx < 8
            and not (
                sentences[end - 1].terminal and sentences[end].start - sentences[end - 1].end > 0.5
            )
        ):
            end += 1
        highlights.append(
            HighlightHint(
                sentence_start=idx,
                sentence_end=end,
                reason="lexical hook cues / audio events (heuristic)",
                strength=clamp01(score),
            )
        )
        taken.add(idx)
    keywords = [k for t in structure.topics for k in t.keywords[:2]]
    return GlobalContext(
        source="heuristic",
        backend="heuristic",
        content_type="unknown",
        summary=f"Heuristic map without LLM: {len(topics)} lexical topics; keywords: "
        + ", ".join(keywords[:12]),
        main_topics=keywords[:6],
        structure="Not available without an LLM backend.",
        topics=topics,
        units=units,
        highlights=highlights,
        speakers=[SpeakerRole(label=s.label, role="unknown") for s in structure.speakers],
    )


class SemanticStage(Stage):
    name = "semantic"
    version = "2"
    scope = "source"
    deps = ("structure",)
    description = "Layer 2: global summary, topic map, narrative units"

    def config_slice(self, ctx: RunContext) -> Any:
        mode = resolve_mode(ctx)
        return {
            "semantic": ctx.cfg.semantic,
            "mode": mode,
            "reasoner": ctx.engine.identity("global_map") if mode == "llm" else None,
            "prompt_version": PROMPT_VERSION,
            "user_metadata": ctx.source.user_metadata,
        }

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        structure = inputs["structure"].load("structure.json", StructuredContext)
        if not structure.sentences:
            raise ConfigError("transcript is empty: no speech found in the source video")
        if resolve_mode(ctx) == "llm":
            global_ctx = llm_global_map(ctx, structure)
        else:
            global_ctx = heuristic_global_map(structure)
        write_model(out_dir / GLOBAL_FILE, global_ctx)
        return {
            "source": global_ctx.source,
            "topics": len(global_ctx.topics),
            "units": len(global_ctx.units),
            "highlights": len(global_ctx.highlights),
            "chunks": global_ctx.chunks,
        }
