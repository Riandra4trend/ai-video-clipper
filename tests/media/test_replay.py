from __future__ import annotations

import pytest

from clipper.media.download import video_metadata
from clipper.media.replay import clean_heatmap, replay_interest


def test_heatmap_is_real_validated_metadata_not_an_editorial_score() -> None:
    valid = {"start_time": 20, "end_time": 30, "value": 0.9}
    bins = clean_heatmap(
        [
            valid,
            {"start_time": 0, "end_time": 10, "value": 0.2},
            {"start_time": -1, "end_time": 4, "value": 1},
            {"start_time": 10, "end_time": 9, "value": 1},
            {"start_time": 1, "end_time": 3, "value": float("nan")},
            {},
            "invalid",
        ]
    )
    assert len(bins) == 2
    assert replay_interest(bins, 5, 25) == pytest.approx(0.55)
    assert replay_interest(bins, 100, 120) == 0
    assert video_metadata({"title": "No replay data"}) == {"title": "No replay data"}
    assert video_metadata({"heatmap": [valid]})["replay_heatmap"] == [valid]


def test_nonfinite_and_nonlist_data_are_ignored() -> None:
    assert clean_heatmap(None) == []
    assert clean_heatmap({"value": 1}) == []
    assert clean_heatmap([{"start_time": 0, "end_time": float("inf"), "value": 1}]) == []
