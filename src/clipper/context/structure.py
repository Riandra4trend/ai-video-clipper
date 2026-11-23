"""Layer 1: structured context built from raw evidence (references, not copies).

Sentences and paragraphs, pauses, word-level speaker runs, speaker statistics (with face
mapping), lexical topic segments, scene and audio-event references.
"""

from __future__ import annotations

import bisect
import itertools
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clipper.config import StructureConfig
from clipper.context.text import (
    TfIdf,
    content_tokens,
    cosine,
    is_terminal,
    join_words,
    looks_like_question,
)
from clipper.pipeline.stage import RunContext, Stage, StageOutput
from clipper.schemas.audio import AudioAnalysis
from clipper.schemas.context import (
    Paragraph,
    Pause,
    Sentence,
    SpeakerRun,
    SpeakerStats,
    StructuredContext,
    TopicSegment,
)
from clipper.schemas.transcript import Diarization, SpeakerTurn, Transcript, Word
from clipper.schemas.visual import SceneAnalysis, VisualAnalysis
from clipper.storage.io import write_model

STRUCTURE_FILE = "structure.json"
STRONG_PAUSE_S = 1.2
SEGMENT_PAUSE_S = 0.6
PUNCTUATED_SHARE = 0.5
"""A transcript marks its sentence ends when at least this share of its clear pauses (>=
SEGMENT_PAUSE_S) follow . ? ! - 86% on an English interview, 15% on a fast conversational
Indonesian podcast, where Whisper leaves most sentence ends unpunctuated."""
MIN_PUNCTUATION_EVIDENCE = 10


def transcript_punctuated(words: Sequence[Word]) -> bool:
    """Does the ASR mark sentence ends with punctuation? (Too few pauses to tell: assume so.)"""
    pauses = [a for a, b in itertools.pairwise(words) if b.start - a.end >= SEGMENT_PAUSE_S]
    if len(pauses) < MIN_PUNCTUATION_EVIDENCE:
        return True
    return sum(is_terminal(w.text) for w in pauses) >= PUNCTUATED_SHARE * len(pauses)


def ends_sentence(words: Sequence[Word], k: int, punctuated: bool) -> bool:
    """``words[k]`` closes a sentence: terminal punctuation or, in a transcript that leaves
    sentence ends unmarked, a clear pause after it (or the end of the transcript)."""
    if is_terminal(words[k].text):
        return True
    return not punctuated and (
        k + 1 >= len(words) or words[k + 1].start - words[k].end >= SEGMENT_PAUSE_S
    )


# ---------------------------------------------------------------- speakers


def assign_word_speakers(words: Sequence[Word], turns: Sequence[SpeakerTurn]) -> list[str | None]:
    """Speaker with the largest overlap per word (nearest turn within 0.3 s as fallback)."""
    if not turns:
        return [None] * len(words)
    ordered = sorted(turns, key=lambda t: t.start)
    starts = [t.start for t in ordered]
    out: list[str | None] = []
    for w in words:
        lo = max(0, bisect.bisect_right(starts, w.start) - 3)
        best: tuple[float, str | None] = (0.0, None)
        nearest: tuple[float, str | None] = (0.3, None)
        for turn in ordered[lo : lo + 8]:
            ov = min(w.end, turn.end) - max(w.start, turn.start)
            if ov > best[0]:
                best = (ov, turn.speaker)
            gap = max(turn.start - w.end, w.start - turn.end, 0.0)
            if gap < nearest[0]:
                nearest = (gap, turn.speaker)
        out.append(best[1] if best[1] is not None else nearest[1])
    return out


FLIP_MAX_S = 1.0
FLIP_MAX_WORDS = 3
GLUE_GAP_S = 0.3
CLAUSE_PUNCT = (",", ";", ":")
CLAUSE_MIN_GAP_S = 0.1
SPLIT_PAUSE_S = 0.6


def smooth_word_speakers(words: Sequence[Word], labels: Sequence[str | None]) -> list[str | None]:
    """Relabel short diarization flips glued into another speaker's utterance.

    A run of <= 3 words / < 1 s that continues an unfinished phrase without a pause (previous
    word not terminal, gap < 0.3 s) belongs to the previous speaker; one that leads into the
    next speaker's phrase the same way belongs to the next speaker. Runs separated by pauses
    are real turns (e.g. a one-word reply) and are kept.
    """
    out = list(labels)
    n = len(words)
    a = 0
    while a < n:
        b = a + 1
        while b < n and out[b] == out[a]:
            b += 1
        label = out[a]
        short = b - a <= FLIP_MAX_WORDS and words[b - 1].end - words[a].start < FLIP_MAX_S
        if label is not None and short:
            prev = out[a - 1] if a > 0 else None
            nxt = out[b] if b < n else None
            if (
                prev not in (None, label)
                and words[a].start - words[a - 1].end < GLUE_GAP_S
                and not is_terminal(words[a - 1].text)
            ):
                out[a:b] = [prev] * (b - a)
            elif (
                nxt not in (None, label)
                and words[b].start - words[b - 1].end < GLUE_GAP_S
                and not is_terminal(words[b - 1].text)
            ):
                out[a:b] = [nxt] * (b - a)
        a = b
    return out


def speaker_runs(word_speakers: Sequence[str | None]) -> list[SpeakerRun]:
    runs: list[SpeakerRun] = []
    start = 0
    for i in range(1, len(word_speakers) + 1):
        if i == len(word_speakers) or word_speakers[i] != word_speakers[start]:
            label = word_speakers[start]
            if label is not None:
                runs.append(SpeakerRun(word_start=start, word_end=i, speaker=label))
            start = i
    return runs


# ---------------------------------------------------------------- sentences


def _gap_after(words: Sequence[Word], k: int) -> float:
    return words[k + 1].start - words[k].end if k + 1 < len(words) else 0.0


def _clause_split(words: Sequence[Word], start: int, i: int, min_start_s: float) -> int | None:
    """Last clause boundary in ``words[start..i]`` (comma/semicolon/colon followed by a short
    gap, or a real pause) that leaves at least ``min_start_s`` in the first part."""
    for k in range(i, start - 1, -1):
        if words[k].end - words[start].start < min_start_s:
            return None
        gap = _gap_after(words, k)
        text = words[k].text.rstrip()
        if (text.endswith(CLAUSE_PUNCT) and gap >= CLAUSE_MIN_GAP_S) or gap >= SPLIT_PAUSE_S:
            return k
    return None


def split_sentences(
    transcript: Transcript,
    word_speakers: Sequence[str | None],
    cfg: StructureConfig,
    *,
    split_on_speakers: bool = True,
) -> list[tuple[int, int]]:
    """Half-open word ranges of sentences.

    Boundaries: terminal punctuation, strong pauses, speaker changes (only when the labels are
    consistent: noisy diarization flips mid-phrase), unpunctuated ASR segment ends followed by a
    pause. Over-long run-on sentences are split at their last clause boundary (comma/pause),
    never at a hesitation inside a phrase when a clause break exists.
    """
    words = transcript.words
    if not words:
        return []
    seg_end_words = {s.word_end - 1 for s in transcript.segments if not s.dropped}
    bounds: list[tuple[int, int]] = []
    start = 0
    for i, w in enumerate(words):
        last = i == len(words) - 1
        gap = 0.0 if last else words[i + 1].start - w.end
        if w.end - words[start].start >= cfg.max_sentence_s:
            k = _clause_split(words, start, i, 0.4 * cfg.max_sentence_s)
            if k is not None and k < i:
                bounds.append((start, k + 1))
                start = k + 1
        speaker_change = (
            split_on_speakers
            and not last
            and word_speakers[i] is not None
            and word_speakers[i + 1] is not None
            and word_speakers[i] != word_speakers[i + 1]
        )
        unpunctuated = not w.text.rstrip().endswith((*CLAUSE_PUNCT, ".", "?", "!", "…"))
        duration = w.end - words[start].start
        boundary = (
            last
            or is_terminal(w.text)
            or gap >= STRONG_PAUSE_S
            or speaker_change
            or (i in seg_end_words and unpunctuated and gap >= SEGMENT_PAUSE_S)
            or (duration >= cfg.max_sentence_s and gap >= 0.25)
            or duration >= cfg.max_sentence_s * 1.6
        )
        if boundary:
            bounds.append((start, i + 1))
            start = i + 1
    return bounds


def build_sentences(
    transcript: Transcript,
    word_speakers: Sequence[str | None],
    bounds: Sequence[tuple[int, int]],
    scenes: SceneAnalysis,
    audio: AudioAnalysis,
    *,
    punctuated: bool = True,
) -> list[Sentence]:
    words = transcript.words
    scene_starts = [s.start for s in scenes.scenes]
    events = sorted(enumerate(audio.events), key=lambda e: e[1].start)
    sentences: list[Sentence] = []
    for idx, (ws, we) in enumerate(bounds):
        span = words[ws:we]
        text = join_words((w.text for w in span), transcript.language)
        start, end = span[0].start, span[-1].end
        dur_by_speaker: defaultdict[str, float] = defaultdict(float)
        for w, spk in zip(span, word_speakers[ws:we], strict=True):
            if spk is not None:
                dur_by_speaker[spk] += max(0.01, w.end - w.start)
        speaker = None
        conf = None
        if dur_by_speaker:
            speaker, d = max(dur_by_speaker.items(), key=lambda kv: kv[1])
            conf = round(d / max(1e-6, sum(dur_by_speaker.values())), 3)
        mid = (start + end) / 2
        scene = None
        if scene_starts:
            scene = scenes.scenes[max(0, bisect.bisect_right(scene_starts, mid) - 1)].i
        ev_ids = [i for i, e in events if e.start < end and e.end > start and e.label != "silence"]
        sentences.append(
            Sentence(
                i=idx,
                start=round(start, 3),
                end=round(end, 3),
                word_start=ws,
                word_end=we,
                text=text,
                speaker=speaker,
                speaker_confidence=conf,
                is_question=looks_like_question(text),
                terminal=ends_sentence(words, we - 1, punctuated),
                low_conf_words=sum(1 for w in span if w.prob < 0.5),
                scene=scene,
                events=ev_ids,
            )
        )
    return sentences


def build_paragraphs(sentences: Sequence[Sentence], cfg: StructureConfig) -> list[Paragraph]:
    paragraphs: list[Paragraph] = []
    start = 0
    for i in range(1, len(sentences) + 1):
        close = i == len(sentences)
        if not close:
            prev, cur = sentences[i - 1], sentences[i]
            close = (
                cur.speaker != prev.speaker
                or cur.start - prev.end >= cfg.paragraph_pause_s
                or i - start >= 8
                or cur.end - sentences[start].start > 75
            )
        if close and start < i:
            group = sentences[start:i]
            paragraphs.append(
                Paragraph(
                    i=len(paragraphs),
                    start=group[0].start,
                    end=group[-1].end,
                    sentence_start=start,
                    sentence_end=i,
                    speaker=group[0].speaker,
                )
            )
            start = i
    return paragraphs


def find_pauses(words: Sequence[Word], min_pause_s: float) -> list[Pause]:
    return [
        Pause(start=a.end, end=b.start, after_word=a.i)
        for a, b in itertools.pairwise(words)
        if b.start - a.end >= min_pause_s
    ]


# ---------------------------------------------------------------- topics


def lexical_topics(sentences: Sequence[Sentence], cfg: StructureConfig) -> list[TopicSegment]:
    """TextTiling-style segmentation: depth of TF-IDF similarity valleys between blocks."""
    n = len(sentences)
    if n == 0:
        return []
    docs = [content_tokens(s.text) for s in sentences]
    model = TfIdf(docs)
    k = max(2, cfg.topic_block_sentences)
    min_len = max(2, cfg.topic_min_sentences)
    sims: list[float] = []
    for gap in range(1, n):
        left = [t for d in docs[max(0, gap - k) : gap] for t in d]
        right = [t for d in docs[gap : gap + k] for t in d]
        sims.append(cosine(model.vector(left), model.vector(right)))
    boundaries: list[int] = []
    if sims:
        depths = []
        for g, sim in enumerate(sims):
            left_peak = max(sims[max(0, g - k) : g + 1])
            right_peak = max(sims[g : g + k + 1])
            depths.append((left_peak - sim) + (right_peak - sim))
        mean = sum(depths) / len(depths)
        std = (sum((d - mean) ** 2 for d in depths) / len(depths)) ** 0.5
        threshold = mean + 0.5 * std
        candidates = sorted(
            ((d, g + 1) for g, d in enumerate(depths) if d > threshold and d > 0.05),
            reverse=True,
        )
        for _, pos in candidates:
            if all(abs(pos - b) >= min_len for b in boundaries) and min_len <= pos <= n - min_len:
                boundaries.append(pos)
        boundaries.sort()
    edges = [0, *boundaries, n]
    topics: list[TopicSegment] = []
    for a, b in itertools.pairwise(edges):
        tokens = [t for d in docs[a:b] for t in d]
        topics.append(
            TopicSegment(
                id=f"t{len(topics) + 1}",
                sentence_start=a,
                sentence_end=b,
                start=sentences[a].start,
                end=sentences[b - 1].end,
                keywords=model.top_terms(tokens, 8),
            )
        )
    return topics


# ---------------------------------------------------------------- stage


def speaker_stats(
    sentences: Sequence[Sentence],
    words: Sequence[Word],
    word_speakers: Sequence[str | None],
    face_map: Mapping[str, tuple[int, float]],
) -> list[SpeakerStats]:
    talk: defaultdict[str, float] = defaultdict(float)
    count: Counter[str] = Counter()
    for w, spk in zip(words, word_speakers, strict=True):
        if spk is not None:
            talk[spk] += w.end - w.start
            count[spk] += 1
    turns: Counter[str] = Counter()
    prev = None
    for s in sentences:
        if s.speaker is not None and s.speaker != prev:
            turns[s.speaker] += 1
        prev = s.speaker
    return [
        SpeakerStats(
            label=label,
            talk_time=round(talk[label], 2),
            words=count[label],
            turns=turns[label],
            face_track=face_map[label][0] if label in face_map else None,
        )
        for label in sorted(talk)
    ]


MAIN_SPEAKER_SHARE = 0.03
MAX_MINOR_SHARE = 0.10


def main_speakers(speakers: Sequence[SpeakerStats]) -> list[SpeakerStats]:
    """Labels holding at least 3% of the talk time (the rest is usually clustering noise or
    brief bystanders such as mission control)."""
    total = sum(s.talk_time for s in speakers)
    if total <= 0:
        return []
    return [s for s in speakers if s.talk_time / total >= MAIN_SPEAKER_SHARE]


def diarization_consistent(speakers: Sequence[SpeakerStats]) -> bool:
    """1-8 main speakers that together cover >= 90% of the talk time."""
    total = sum(s.talk_time for s in speakers)
    main = main_speakers(speakers)
    if total <= 0 or not 1 <= len(main) <= 8:
        return False
    return 1 - sum(s.talk_time for s in main) / total < MAX_MINOR_SHARE


class StructureStage(Stage):
    name = "structure"
    version = "3"  # 3: pause-ended sentences when the ASR does not punctuate; no splits at
    # speaker changes when the diarization labels are inconsistent
    scope = "source"
    deps = ("transcribe", "diarize", "vad", "scenes", "audio", "visual")
    description = "Layer 1: sentences, paragraphs, speakers, topics, references"

    def config_slice(self, ctx: RunContext) -> Any:
        return ctx.cfg.structure

    def run(
        self, ctx: RunContext, inputs: Mapping[str, StageOutput], out_dir: Path
    ) -> dict[str, Any]:
        from clipper.vision.speaker import map_speakers_to_tracks

        transcript = inputs["transcribe"].load("transcript.json", Transcript)
        diar = inputs["diarize"].load("diarization.json", Diarization)
        scenes = inputs["scenes"].load("scenes.json", SceneAnalysis)
        audio = inputs["audio"].load("audio_analysis.json", AudioAnalysis)
        visual = inputs["visual"].load("visual.json", VisualAnalysis)
        cfg = ctx.cfg.structure

        word_speakers = smooth_word_speakers(
            transcript.words, assign_word_speakers(transcript.words, diar.turns)
        )
        # Talk time per label comes from the words alone, so label consistency (which decides
        # whether speaker changes may split sentences) is known before splitting.
        labels_reliable = (
            diar.enabled
            and diar.overlap_ratio < 0.3
            and diarization_consistent(speaker_stats([], transcript.words, word_speakers, {}))
        )
        punctuated = transcript_punctuated(transcript.words)
        bounds = split_sentences(transcript, word_speakers, cfg, split_on_speakers=labels_reliable)
        sentences = build_sentences(
            transcript, word_speakers, bounds, scenes, audio, punctuated=punctuated
        )
        face_map = map_speakers_to_tracks(visual.samples, diar.turns) if diar.turns else {}
        speakers = speaker_stats(sentences, transcript.words, word_speakers, face_map)
        structure = StructuredContext(
            language=transcript.language,
            sentences=sentences,
            paragraphs=build_paragraphs(sentences, cfg),
            pauses=find_pauses(transcript.words, cfg.min_pause_s),
            speaker_runs=speaker_runs(word_speakers),
            speakers=speakers,
            topics=lexical_topics(sentences, cfg),
            diarization_reliable=labels_reliable,
        )
        write_model(out_dir / STRUCTURE_FILE, structure)
        return {
            "sentences": len(sentences),
            "paragraphs": len(structure.paragraphs),
            "topics": len(structure.topics),
            "speakers": len(structure.speakers),
            "main_speakers": len(main_speakers(speakers)),
            "speakers_with_face": sum(1 for s in structure.speakers if s.face_track is not None),
            "diarization_reliable": structure.diarization_reliable,
            "punctuated": punctuated,
        }
