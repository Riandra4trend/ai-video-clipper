from __future__ import annotations

from clipper.config import StructureConfig
from clipper.context.structure import (
    assign_word_speakers,
    lexical_topics,
    smooth_word_speakers,
    split_sentences,
)
from clipper.schemas.transcript import AsrSegment, SpeakerTurn, Transcript, Word
from factories import make_structure, make_transcript


def _words(spec: list[tuple[str, float, float]]) -> list[Word]:
    return [Word(i=i, text=t, start=s, end=e, prob=0.9) for i, (t, s, e) in enumerate(spec)]


def _transcript(words: list[Word], seg_ends: list[int] | None = None) -> Transcript:
    ends = seg_ends or [len(words)]
    segments = []
    begin = 0
    for k, end in enumerate(ends):
        segments.append(
            AsrSegment(
                id=k,
                start=words[begin].start,
                end=words[end - 1].end,
                text="",
                word_start=begin,
                word_end=end,
                avg_logprob=-0.2,
                no_speech_prob=0.0,
                compression_ratio=1.0,
            )
        )
        begin = end
    return Transcript(
        backend="t",
        model="t",
        device="cpu",
        compute_type="int8",
        language="en",
        language_probability=1.0,
        duration=words[-1].end + 1,
        alignment="whisper-dtw",
        segments=segments,
        words=words,
    )


def test_glued_label_flip_is_smoothed_but_pause_separated_reply_kept() -> None:
    words = _words(
        [
            ("Combustion", 0.0, 0.4),
            ("experiments.", 0.4, 0.9),  # isolated reply
            ("I", 4.0, 4.2),
            ("assume", 4.2, 4.6),
            ("extinguishers", 4.6, 5.3),
            ("are", 5.3, 5.5),
            ("all", 5.5, 5.7),
            ("around", 5.7, 6.1),
            ("the", 6.1, 6.3),
            ("station.", 6.3, 6.9),  # glued flip
            ("That", 10.0, 10.2),
            ("is", 10.2, 10.4),
            ("true.", 10.4, 10.8),
        ]
    )
    labels: list[str | None] = ["D", "D", *["A"] * 6, "B", "B", "C", "C", "C"]
    smoothed = smooth_word_speakers(words, labels)
    assert smoothed[:2] == ["D", "D"]
    assert smoothed[2:10] == ["A"] * 8
    assert smoothed[10:] == ["C"] * 3


def test_overlong_sentence_splits_at_clause_comma_not_mid_phrase_hesitation() -> None:
    spec = []
    t = 0.0
    for k in range(60):
        text = "whatnot," if k == 40 else ("like" if k == 52 else "word")
        spec.append((text, round(t, 3), round(t + 0.45, 3)))
        gap = 0.18 if k == 40 else (0.46 if k == 52 else 0.05)
        t += 0.45 + gap
    words = _words(spec)
    bounds = split_sentences(_transcript(words), ["A"] * len(words), StructureConfig())
    assert bounds[0] == (0, 41)


def test_asr_segment_break_after_comma_does_not_split_question() -> None:
    first = "This overview effect, which so much is written about,".split()
    second = "how do you see the future of politics?".split()
    spec = [(w, 0.4 * k, 0.4 * k + 0.35) for k, w in enumerate(first)]
    offset = spec[-1][2] + 0.9
    spec += [(w, offset + 0.4 * k, offset + 0.4 * k + 0.35) for k, w in enumerate(second)]
    words = _words(spec)
    transcript = _transcript(words, seg_ends=[len(first), len(words)])
    bounds = split_sentences(transcript, ["A"] * len(words), StructureConfig())
    assert bounds == [(0, len(words))]


def test_sentences_split_on_terminal_punctuation_and_speaker_change() -> None:
    _, structure, *_ = make_structure(
        [
            ("A", "Space is loud. You hear fans all day."),
            ("B", "Really?"),
            ("B", "I never knew that"),
        ]
    )
    texts = [s.text for s in structure.sentences]
    assert texts == ["Space is loud.", "You hear fans all day.", "Really?", "I never knew that"]
    assert [s.speaker for s in structure.sentences] == ["A", "A", "B", "B"]
    assert structure.sentences[2].is_question
    assert not structure.sentences[3].terminal


def test_abbreviation_does_not_end_sentence() -> None:
    transcript, turns = make_transcript([("A", "Dr. Smith flew twice.")])
    bounds = split_sentences(transcript, [t.speaker for t in turns] * 4, StructureConfig())
    assert bounds == [(0, 4)]


def test_long_pause_splits_unpunctuated_speech() -> None:
    transcript, _ = make_transcript(
        [("A", "so we waited"), ("A", "then the hatch opened")], sentence_gap=1.5
    )
    bounds = split_sentences(transcript, ["A"] * len(transcript.words), StructureConfig())
    assert bounds == [(0, 3), (3, 7)]


def test_word_speaker_takes_largest_overlap() -> None:
    transcript, _ = make_transcript([("A", "one two three four")])
    turns = [
        SpeakerTurn(start=0.0, end=0.9, speaker="A"),
        SpeakerTurn(start=0.9, end=2.0, speaker="B"),
    ]
    assert assign_word_speakers(transcript.words, turns) == ["A", "A", "B", "B"]


def test_lexical_topics_find_vocabulary_shift() -> None:
    space = [
        ("A", f"The rocket engine burned fuel near orbit station module number {i}.")
        for i in range(10)
    ]
    cooking = [
        ("A", f"The kitchen recipe needs garlic butter pasta sauce bowl number {i}.")
        for i in range(10)
    ]
    _, structure, *_ = make_structure(space + cooking)
    topics = lexical_topics(structure.sentences, StructureConfig(topic_min_sentences=4))
    assert len(topics) == 2
    assert abs(topics[1].sentence_start - 10) <= 1
    assert "rocket" in topics[0].keywords and "garlic" in topics[1].keywords
