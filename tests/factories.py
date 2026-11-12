"""Synthetic evidence builders for editorial/context tests (no media, no models)."""

from __future__ import annotations

from clipper.config import StructureConfig
from clipper.context.retrieval import EvidenceIndex
from clipper.context.structure import (
    assign_word_speakers,
    build_paragraphs,
    build_sentences,
    find_pauses,
    lexical_topics,
    speaker_runs,
    split_sentences,
)
from clipper.schemas.audio import AudioAnalysis
from clipper.schemas.context import GlobalContext, StructuredContext
from clipper.schemas.transcript import AsrSegment, SpeakerTurn, Transcript, Word
from clipper.schemas.visual import Scene, SceneAnalysis, VisualAnalysis


def make_transcript(
    lines: list[tuple[str, str]],
    *,
    word_s: float = 0.4,
    sentence_gap: float = 0.6,
) -> tuple[Transcript, list[SpeakerTurn]]:
    """``lines`` = [(speaker, sentence text)]; each word lasts ``word_s`` (0.05 s gaps)."""
    words: list[Word] = []
    turns: list[SpeakerTurn] = []
    segments: list[AsrSegment] = []
    t = 0.0
    for speaker, text in lines:
        seg_start = len(words)
        start = t
        for token in text.split():
            words.append(
                Word(
                    i=len(words),
                    text=token,
                    start=round(t, 3),
                    end=round(t + word_s - 0.05, 3),
                    prob=0.95,
                )
            )
            t += word_s
        end = words[-1].end
        if turns and turns[-1].speaker == speaker:
            turns[-1] = turns[-1].model_copy(update={"end": end})
        else:
            turns.append(SpeakerTurn(start=start, end=end, speaker=speaker))
        segments.append(
            AsrSegment(
                id=len(segments),
                start=start,
                end=end,
                text=text,
                word_start=seg_start,
                word_end=len(words),
                avg_logprob=-0.2,
                no_speech_prob=0.01,
                compression_ratio=1.2,
            )
        )
        t += sentence_gap
    transcript = Transcript(
        backend="test",
        model="test",
        device="cpu",
        compute_type="int8",
        language="en",
        language_probability=1.0,
        duration=t,
        alignment="whisper-dtw",
        segments=segments,
        words=words,
    )
    return transcript, turns


def make_structure(
    lines: list[tuple[str, str]], cfg: StructureConfig | None = None
) -> tuple[Transcript, StructuredContext, SceneAnalysis, AudioAnalysis, VisualAnalysis]:
    cfg = cfg or StructureConfig()
    transcript, turns = make_transcript(lines)
    scenes = SceneAnalysis(
        detector="test",
        threshold=0,
        scenes=[Scene(i=0, start=0, end=transcript.duration)],
        keyframes=[],
    )
    audio = AudioAnalysis(
        hop_s=0.1,
        rms_db=[-20.0] * int(transcript.duration * 10 + 1),
        onset=[],
        loudness_mean_db=-20,
        loudness_p95_db=-15,
        event_detector="energy-only",
    )
    visual = VisualAnalysis(
        sample_fps=1,
        analysis_width=640,
        analysis_height=360,
        detector="test",
        landmarker=False,
        samples=[],
        tracks=[],
        shots=[],
    )
    speakers = assign_word_speakers(transcript.words, turns)
    bounds = split_sentences(transcript, speakers, cfg)
    sentences = build_sentences(transcript, speakers, bounds, scenes, audio)
    structure = StructuredContext(
        language="en",
        sentences=sentences,
        paragraphs=build_paragraphs(sentences, cfg),
        pauses=find_pauses(transcript.words, cfg.min_pause_s),
        speaker_runs=speaker_runs(speakers),
        speakers=[],
        topics=lexical_topics(sentences, cfg),
        diarization_reliable=True,
    )
    return transcript, structure, scenes, audio, visual


def make_index(lines: list[tuple[str, str]]) -> EvidenceIndex:
    _, structure, scenes, audio, visual = make_structure(lines)
    global_ctx = GlobalContext(
        source="heuristic",
        backend="heuristic",
        content_type="test",
        summary="test video",
        main_topics=[],
        structure="",
        topics=[],
        units=[],
        highlights=[],
    )
    return EvidenceIndex(structure, global_ctx, scenes, audio, visual)
