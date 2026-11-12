from __future__ import annotations

import random
from pathlib import Path

from clipper.evaluation.metrics import corpus_wer, match_clips, read_reference_text
from clipper.render.subtitles import normalize_words, word_error_rate


def test_corpus_wer_counts_known_edits_exactly() -> None:
    ref = [f"w{i}" for i in range(20)]
    hyp = list(ref)
    hyp[3] = "typo"  # substitution
    del hyp[10]  # deletion
    hyp.insert(15, "um")  # insertion
    assert corpus_wer(ref, hyp) == word_error_rate(ref, hyp) == 3 / 20
    assert corpus_wer(ref, ref) == 0.0
    assert corpus_wer([], ["x"]) == 1.0


def test_corpus_wer_never_underestimates_exact_wer() -> None:
    rng = random.Random(7)
    vocab = [f"v{i}" for i in range(30)]
    for _ in range(25):
        ref = [rng.choice(vocab) for _ in range(rng.randint(5, 60))]
        hyp = [w if rng.random() > 0.2 else rng.choice(vocab) for w in ref]
        hyp = [w for w in hyp if rng.random() > 0.05]
        exact = word_error_rate(ref, hyp)
        assert exact - 1e-12 <= corpus_wer(ref, hyp) <= exact + 0.25


def test_reference_captions_drop_cues_and_markup(tmp_path: Path) -> None:
    srt = tmp_path / "ref.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n>> Hello [laughter] there,\n\n"
        "2\n00:00:02,500 --> 00:00:04,000\n<i>General</i> Kenobi (applause)\n",
        encoding="utf-8",
    )
    assert normalize_words(read_reference_text(srt)) == ["hello", "there", "general", "kenobi"]


def test_clip_matching_is_one_to_one_by_best_overlap() -> None:
    predicted = [(0.0, 10.0), (12.0, 20.0), (50.0, 60.0)]
    reference = [(1.0, 11.0), (2.0, 9.0), (51.0, 62.0)]  # IoUs: 0.82, 0.70, 0.75
    matches = match_clips(predicted, reference, min_iou=0.5)
    assert [(i, j) for i, j, _ in matches] == [(0, 0), (2, 2)]
