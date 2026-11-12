"""Layer 4: task-specific context packs with progressive expansion.

``EvidenceIndex`` answers "what evidence touches this span?" over all layers; ``build_pack``
renders only that evidence (candidate transcript, neighbours, topic, narrative links,
visual/audio notes, local dependency flags) so a decision never needs the full transcript.
"""

from __future__ import annotations

import bisect
from collections import Counter
from collections.abc import Mapping, Sequence

from clipper.context.formatting import paragraph_starts, render_sentences, speaker_alias
from clipper.context.text import has_leading_reference, starts_with_connector
from clipper.reasoning.engine import estimate_tokens as est_tokens
from clipper.schemas.audio import AudioAnalysis, AudioEvent
from clipper.schemas.common import fmt_ts, overlap
from clipper.schemas.context import (
    ContextPack,
    GlobalContext,
    NarrativeUnit,
    SemanticTopic,
    StructuredContext,
)
from clipper.schemas.visual import Keyframe, SceneAnalysis, ShotInfo, VisualAnalysis

NOTE_EVENT_LABELS = {"laughter", "applause", "cheering", "music", "emphasis"}


class EvidenceIndex:
    def __init__(
        self,
        structure: StructuredContext,
        global_ctx: GlobalContext,
        scenes: SceneAnalysis,
        audio: AudioAnalysis,
        visual: VisualAnalysis,
        speaker_names: Mapping[str, str] | None = None,
    ) -> None:
        self.structure = structure
        self.sentences = structure.sentences
        self.global_ctx = global_ctx
        self.scenes = scenes
        self.audio = audio
        self.visual = visual
        self.names = dict(speaker_names or {})
        self.par_starts = paragraph_starts(structure.paragraphs)
        self.units = {u.id: u for u in global_ctx.units}
        self._sample_t = [s.t for s in visual.samples]
        self._shots = {s.scene: s for s in visual.shots}
        self._kf = sorted(scenes.keyframes, key=lambda k: k.t)
        self._kf_t = [k.t for k in self._kf]
        self.track_speaker = {
            s.face_track: s.label for s in structure.speakers if s.face_track is not None
        }

    # ------------------------------------------------------------ lookups

    def span_time(self, s_start: int, s_end: int) -> tuple[float, float]:
        return self.sentences[s_start].start, self.sentences[s_end - 1].end

    def topic_for(self, s_start: int, s_end: int) -> SemanticTopic | None:
        best: tuple[int, SemanticTopic | None] = (0, None)
        for t in self.global_ctx.topics:
            ov = min(s_end, t.sentence_end) - max(s_start, t.sentence_start)
            if ov > best[0]:
                best = (ov, t)
        return best[1]

    def lexical_topic_ids(self, s_start: int, s_end: int) -> list[str]:
        return [
            t.id
            for t in self.structure.topics
            if t.sentence_start < s_end and t.sentence_end > s_start
        ]

    def units_overlapping(self, s_start: int, s_end: int) -> list[NarrativeUnit]:
        return [
            u
            for u in self.global_ctx.units
            if u.sentence_start < s_end and u.sentence_end > s_start
        ]

    def shots_in(self, t0: float, t1: float) -> list[tuple[float, float, ShotInfo | None]]:
        out = []
        for sc in self.scenes.scenes:
            ov = overlap(sc.start, sc.end, t0, t1)
            if ov > 0:
                out.append((max(sc.start, t0), min(sc.end, t1), self._shots.get(sc.i)))
        return out

    def keyframes_in(self, t0: float, t1: float, limit: int = 4) -> list[Keyframe]:
        lo = bisect.bisect_left(self._kf_t, t0)
        hi = bisect.bisect_right(self._kf_t, t1)
        frames = self._kf[lo:hi]
        if len(frames) > limit:
            step = len(frames) / limit
            frames = [frames[int(i * step)] for i in range(limit)]
        return frames

    def events_in(self, t0: float, t1: float) -> list[tuple[int, AudioEvent]]:
        return [
            (i, e)
            for i, e in enumerate(self.audio.events)
            if e.label in NOTE_EVENT_LABELS and e.start < t1 and e.end > t0
        ]

    def face_presence(self, t0: float, t1: float) -> float:
        lo = bisect.bisect_left(self._sample_t, t0)
        hi = bisect.bisect_right(self._sample_t, t1)
        samples = self.visual.samples[lo:hi]
        if not samples:
            return 0.0
        return sum(1 for s in samples if s.faces) / len(samples)

    def screen_share(self, t0: float, t1: float) -> float:
        total = max(1e-6, t1 - t0)
        return (
            sum(
                (b - a)
                for a, b, shot in self.shots_in(t0, t1)
                if shot and shot.shot_type == "screen"
            )
            / total
        )

    def active_speaker_summary(self, t0: float, t1: float) -> str:
        lo = bisect.bisect_left(self._sample_t, t0)
        hi = bisect.bisect_right(self._sample_t, t1)
        tracks = Counter(
            s.active_track for s in self.visual.samples[lo:hi] if s.active_track is not None
        )
        if not tracks:
            return "no reliable active-speaker face"
        parts = []
        for track, n in tracks.most_common(2):
            who = self.track_speaker.get(track)
            label = speaker_alias(who, self.names) if who else f"face {track}"
            parts.append(f"{label} ({n * 100 // max(1, sum(tracks.values()))}%)")
        return "on-screen speaker: " + ", ".join(parts)

    # ------------------------------------------------------------ dependency detection

    def dependency_flags(self, s_start: int, s_end: int) -> list[str]:
        sents = self.sentences
        first, last = sents[s_start], sents[s_end - 1]
        flags: list[str] = []
        if starts_with_connector(first.text):
            flags.append("starts_with_connector")
        if has_leading_reference(first.text):
            flags.append("leading_reference")
        if s_start > 0:
            prev = sents[s_start - 1]
            if prev.is_question and prev.speaker != first.speaker:
                flags.append("answers_previous_question")
            if not prev.terminal:
                flags.append("starts_mid_sentence")
        if last.is_question:
            flags.append("ends_with_question")
        if not last.terminal:
            flags.append("no_terminal_punctuation")
        if s_end < len(sents):
            nxt = sents[s_end]
            if (
                nxt.speaker == last.speaker
                and nxt.start - last.end < 0.3
                and starts_with_connector(nxt.text)
            ):
                flags.append("continues_after")
        for u in self.units_overlapping(s_start, s_end):
            for dep in u.depends_on:
                d = self.units.get(dep)
                if d is not None and d.sentence_start < s_start:
                    flags.append(f"depends_on:{dep}")
            if u.kind == "story" and u.sentence_end > s_end:
                flags.append("story_continues_after")
            if u.kind in {"question"} and u.sentence_end >= s_end:
                flags.append("ends_inside_question")
        words = sum(s.word_end - s.word_start for s in sents[s_start:s_end])
        low = sum(s.low_conf_words for s in sents[s_start:s_end])
        if words and low / words > 0.15:
            flags.append("low_asr_confidence")
        return sorted(set(flags))


def pre_expansion(flags: Sequence[str], step: int) -> tuple[int, int]:
    """Extra (before, after) sentences to include up front, based on local flags."""
    before = (
        step
        if any(
            f in flags
            for f in (
                "starts_with_connector",
                "leading_reference",
                "answers_previous_question",
                "starts_mid_sentence",
            )
        )
        or any(f.startswith("depends_on:") for f in flags)
        else 0
    )
    after = (
        step
        if any(
            f in flags
            for f in (
                "story_continues_after",
                "ends_with_question",
                "continues_after",
                "ends_inside_question",
                "no_terminal_punctuation",
            )
        )
        else 0
    )
    return before, after


def build_pack(
    index: EvidenceIndex,
    candidate_id: str,
    core: tuple[int, int],
    *,
    before: int,
    after: int,
    level: int,
) -> ContextPack:
    sents = index.sentences
    c0, c1 = core
    b0 = max(0, c0 - before)
    a1 = min(len(sents), c1 + after)
    t0, t1 = index.span_time(c0, c1)
    flags = index.dependency_flags(c0, c1)
    lines: list[str] = []
    g = index.global_ctx
    lines.append(f"Video summary: {g.summary}")
    topic = index.topic_for(c0, c1)
    topic_ids: list[str] = []
    if topic is not None:
        topic_ids.append(topic.id)
        lines.append(f'Topic {topic.id} "{topic.title}": {topic.summary}')
    topic_ids += index.lexical_topic_ids(c0, c1)

    units = index.units_overlapping(b0, a1)
    unit_ids = [u.id for u in units]
    dep_ids = [
        dep
        for u in units
        for dep in u.depends_on
        if dep in index.units and index.units[dep].sentence_end <= b0
    ]
    if units or dep_ids:
        lines.append("Narrative units (from the whole-video map):")
        for u in units:
            dep = f" (depends on {', '.join(u.depends_on)})" if u.depends_on else ""
            lines.append(
                f"- {u.id} {u.kind} [{u.sentence_start}-{u.sentence_end - 1}]: {u.summary}{dep}"
            )
        for dep in dict.fromkeys(dep_ids):
            d = index.units[dep]
            first = sents[d.sentence_start].text
            lines.append(
                f"- {d.id} {d.kind} [{d.sentence_start}-{d.sentence_end - 1}] (earlier, not "
                f'shown in full): {d.summary} First line: "{first[:200]}"'
            )
            unit_ids.append(d.id)

    markers = {
        c0: f">>> CANDIDATE START (proposed clip = sentences [{c0}]-[{c1 - 1}])",
        c1: "<<< CANDIDATE END",
    }
    lines.append("Transcript (numbers in brackets are sentence ids):")
    lines.append(
        render_sentences(
            sents, b0, a1, paragraph_starts=index.par_starts, names=index.names, markers=markers
        )
    )
    if b0 > 0:
        lines.append(f"(transcript continues before [{b0}] and is available on request)")
    if a1 < len(sents):
        lines.append(f"(transcript continues after [{a1 - 1}] and is available on request)")

    visual_notes = []
    for a, b, shot in index.shots_in(t0, t1):
        if shot is None:
            continue
        visual_notes.append(
            f"{fmt_ts(a)}-{fmt_ts(b)} {shot.shot_type} shot, {shot.face_count} face(s)"
            + (", on-screen text/slides likely" if shot.screen_score >= 0.5 else "")
        )
    keyframes = index.keyframes_in(t0, t1)
    lines.append(
        "Visual notes: "
        + ("; ".join(visual_notes[:6]) or "no scene data")
        + f". Faces visible {index.face_presence(t0, t1) * 100:.0f}% of the time; "
        + index.active_speaker_summary(t0, t1)
        + "."
    )
    events = index.events_in(t0, t1)
    if events:
        lines.append(
            "Audio notes: "
            + "; ".join(f"{e.label} @{fmt_ts(e.start)} ({e.score:.2f})" for _, e in events[:8])
        )
    lines.append("Local flags: " + (", ".join(flags) if flags else "none"))
    text = "\n".join(lines)
    return ContextPack(
        candidate_id=candidate_id,
        level=level,
        core_sentences=(c0, c1),
        before_sentences=(b0, c0),
        after_sentences=(c1, a1),
        topic_ids=topic_ids,
        unit_ids=list(dict.fromkeys(unit_ids)),
        keyframe_times=[k.t for k in keyframes],
        event_ids=[i for i, _ in events],
        dependency_flags=flags,
        text=text,
        chars=len(text),
        est_tokens=est_tokens(len(text)),
    )
