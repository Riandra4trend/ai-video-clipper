from __future__ import annotations

import itertools

from clipper.asr.transcribe import (
    RawSegment,
    RawWord,
    build_transcript_items,
    hallucination_reasons,
    quietest_cut,
)
from clipper.config import AsrConfig


def seg(
    text: str,
    *,
    logprob: float = -0.3,
    no_speech: float = 0.05,
    ratio: float = 1.4,
    start: float = 0.0,
    end: float = 1.0,
    words: list[RawWord] | None = None,
) -> RawSegment:
    return RawSegment(
        start=start,
        end=end,
        text=text,
        avg_logprob=logprob,
        no_speech_prob=no_speech,
        compression_ratio=ratio,
        words=words or [],
    )


CFG = AsrConfig()


def test_low_confidence_over_non_speech_is_dropped_only_when_both_conditions_hold() -> None:
    reasons = hallucination_reasons(
        [
            seg("Thanks for watching!", logprob=-1.4, no_speech=0.9),
            seg("Quiet but confident words here.", logprob=-0.2, no_speech=0.9),
            seg("Mumbled but clearly speech.", logprob=-1.4, no_speech=0.1),
        ],
        CFG,
    )
    assert reasons == ["silence", None, None]


def test_highly_compressible_text_is_dropped() -> None:
    reasons = hallucination_reasons([seg("la la la la la la la la", ratio=3.1)], CFG)
    assert reasons == ["compression"]


def test_verbatim_repeat_loop_keeps_first_occurrence_only() -> None:
    line = "And we will be right back after this."
    reasons = hallucination_reasons(
        [seg("Welcome to the show."), seg(line), seg(line.upper()), seg(line), seg("New topic.")],
        CFG,
    )
    assert reasons == [None, None, "repeat", "repeat", None]


def test_short_phrase_repeated_twice_is_kept_but_a_loop_is_not() -> None:
    reasons = hallucination_reasons([seg("Yeah."), seg("yeah"), seg("Yeah!"), seg("Okay.")], CFG)
    assert reasons == [None, None, "repeat", None]
    reasons = hallucination_reasons([seg("There you go."), seg("There you go.")], CFG)
    assert reasons == [None, None]


def test_empty_segments_are_dropped() -> None:
    assert hallucination_reasons([seg("  ...  ")], CFG) == ["empty"]


def test_words_get_global_indices_monotonic_times_and_dropped_words_are_excluded() -> None:
    segments = [
        seg(
            "hello there",
            start=-0.2,
            end=1.0,
            words=[RawWord(-0.2, 0.5, " hello", 1.2), RawWord(0.4, 1.0, " there", 0.9)],
        ),
        seg(
            "ghost text",
            start=1.0,
            end=2.0,
            logprob=-2.0,
            no_speech=0.95,
            words=[RawWord(1.0, 1.5, " ghost", 0.1), RawWord(1.5, 2.0, " text", 0.1)],
        ),
        seg(
            "general kenobi",
            start=2.0,
            end=4.0,
            words=[
                RawWord(2.5, 2.4, " general", 0.8),
                RawWord(2.3, 9.0, " kenobi", -0.1),
                RawWord(3.0, 3.1, "   ", 0.5),
            ],
        ),
    ]
    reasons = hallucination_reasons(segments, CFG)
    out_segments, words = build_transcript_items(segments, reasons, duration=3.5)

    assert [w.text for w in words] == ["hello", "there", "general", "kenobi"]
    assert [w.i for w in words] == list(range(len(words)))
    for prev, cur in itertools.pairwise(words):
        assert cur.start >= prev.end
    assert all(0.0 <= w.start <= w.end <= 3.5 for w in words)
    assert all(0.0 <= w.prob <= 1.0 for w in words)

    assert [s.dropped for s in out_segments] == [False, True, False]
    assert (out_segments[0].word_start, out_segments[0].word_end) == (0, 2)
    assert out_segments[1].word_start == out_segments[1].word_end == 2
    assert (out_segments[2].word_start, out_segments[2].word_end) == (2, 4)
    assert all(0.0 <= s.start <= s.end <= 3.5 for s in out_segments)


def test_window_cut_lands_in_the_quiet_gap() -> None:
    import numpy as np

    sr = 16000
    rng = np.random.default_rng(0)
    audio = (0.3 * rng.standard_normal(sr * 20)).astype(np.float32)
    audio[int(13.0 * sr) : int(13.8 * sr)] = 0.0
    cut = quietest_cut(audio, 10 * sr, sr)
    assert 13.0 * sr <= cut <= 13.8 * sr
