from __future__ import annotations

from clipper.context.retrieval import build_pack, pre_expansion
from clipper.context.text import starts_with_connector
from factories import make_index

LINES = [
    ("A", "Welcome back to the show."),
    ("A", "What surprised you most on the station?"),
    ("B", "Honestly the noise."),
    ("B", "Fans run all day so it is never quiet."),
    ("B", "And that is why we sleep with earplugs."),
    ("A", "Did you ever get used to it?"),
]


def test_dependency_flags_detect_missing_question_and_connector() -> None:
    index = make_index(LINES)
    flags = index.dependency_flags(2, 5)
    assert "answers_previous_question" in flags
    flags = index.dependency_flags(4, 6)
    assert "starts_with_connector" in flags
    assert "leading_reference" in flags
    assert "ends_with_question" in flags


def test_connector_detection_looks_past_discourse_markers() -> None:
    assert starts_with_connector("Okay, so then, but they're very tiny forces.")
    assert starts_with_connector("Yeah, and then the hatch opened.")
    assert starts_with_connector("Oke, jadi begini.")
    assert not starts_with_connector("Well, our Italian is pretty generous.")
    assert not starts_with_connector("Okay.")


def test_pre_expansion_pulls_setup_and_payoff() -> None:
    assert pre_expansion(["answers_previous_question"], 4) == (4, 0)
    assert pre_expansion(["ends_with_question"], 4) == (0, 4)
    assert pre_expansion([], 4) == (0, 0)


def test_pack_marks_candidate_and_respects_window() -> None:
    index = make_index(LINES)
    pack = build_pack(index, "c001", (2, 5), before=1, after=1, level=0)
    assert pack.before_sentences == (1, 2)
    assert pack.after_sentences == (5, 6)
    text = pack.text
    assert "[0]" not in text
    assert "[1] What surprised you most" in text
    start = text.index(">>> CANDIDATE START")
    end = text.index("<<< CANDIDATE END")
    assert start < text.index("[2] Honestly") < text.index("[4] And that") < end
    assert end < text.index("[5] Did you")
    assert "continues before [1]" in text
    assert pack.chars == len(text) and pack.est_tokens > 0
