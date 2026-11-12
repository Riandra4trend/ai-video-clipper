from __future__ import annotations

from clipper.editorial.candidates import WindowScorer, generate_windows, select_diverse
from clipper.schemas.context import ClipDuration, EditorialProfile
from factories import make_index


def _lines(n: int) -> list[tuple[str, str]]:
    return [
        ("A" if i % 4 else "B", f"Sentence number {i} talks about orbit science and crew life.")
        for i in range(n)
    ]


def test_windows_respect_duration_bounds() -> None:
    index = make_index(_lines(40))
    profile = EditorialProfile(clip_duration=ClipDuration(min=10, target=15, max=20))
    windows = generate_windows(index, profile)
    assert windows
    for s0, s1 in windows:
        dur = index.sentences[s1 - 1].end - index.sentences[s0].start
        assert 10 <= dur <= 20


def test_selection_never_returns_heavily_overlapping_windows() -> None:
    index = make_index(_lines(40))
    profile = EditorialProfile(clip_duration=ClipDuration(min=10, target=15, max=20))
    scorer = WindowScorer(index, profile)
    scored = []
    for s0, s1 in generate_windows(index, profile):
        f, flags = scorer.features(s0, s1)
        scored.append((scorer.score(f, flags), s0, s1, flags))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = select_diverse(scored, index, 8)
    sents = index.sentences
    for i, (_, a0, a1, _) in enumerate(chosen):
        for _, b0, b1, _ in chosen[i + 1 :]:
            inter = min(sents[a1 - 1].end, sents[b1 - 1].end) - max(
                sents[a0].start, sents[b0].start
            )
            shorter = min(sents[a1 - 1].end - sents[a0].start, sents[b1 - 1].end - sents[b0].start)
            assert inter <= 0.6 * shorter + 1e-6


def test_avoided_topic_is_flagged_and_penalized() -> None:
    lines = [("A", "We talked about politics and elections all evening long today.")] * 6
    index = make_index(lines)
    neutral = WindowScorer(index, EditorialProfile(clip_duration=ClipDuration(min=5, max=40)))
    avoid = WindowScorer(
        index,
        EditorialProfile(clip_duration=ClipDuration(min=5, max=40), topics_avoid=["politics"]),
    )
    f1, flags1 = neutral.features(0, 6)
    f2, flags2 = avoid.features(0, 6)
    assert "avoid_topic" not in flags1 and "avoid_topic" in flags2
    assert avoid.score(f2, flags2) < neutral.score(f1, flags1) - 0.4
