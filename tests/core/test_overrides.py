from __future__ import annotations

import pytest
from pydantic import ValidationError

from clipper.config import AppConfig, merge_snapshot_overrides, parse_set_options
from clipper.errors import ConfigError
from clipper.schemas.edl import SubtitleStyle


def test_set_options_parse_types_and_keep_hex_colors() -> None:
    parsed = parse_set_options(
        [
            "render.subtitles.highlight_color=#00FF00",
            "discovery.final_count=4",
            "render.aspects=['9:16', '1:1']",
            "review.require_approval=true",
        ]
    )
    assert parsed == {
        "render": {"subtitles": {"highlight_color": "#00FF00"}, "aspects": ["9:16", "1:1"]},
        "discovery": {"final_count": 4},
        "review": {"require_approval": True},
    }
    with pytest.raises(ConfigError):
        parse_set_options(["no-equals-sign"])


def test_template_fills_unset_look_but_explicit_values_win() -> None:
    boxed = SubtitleStyle.model_validate({"template": "boxed", "highlight_color": "#FF0000"})
    assert boxed.back_color == "#000000" and boxed.outline == 0.0
    assert boxed.highlight_color == "#FF0000"
    with pytest.raises(ValidationError):
        SubtitleStyle.model_validate({"template": "sparkles"})
    with pytest.raises(ValidationError):
        SubtitleStyle.model_validate({"primary_color": "white"})


def test_switching_template_on_saved_job_restyles_but_keeps_layout() -> None:
    saved = AppConfig.model_validate(
        {"render": {"subtitles": {"template": "boxed", "margin_v": 0.3}}}
    ).model_dump(mode="json")
    merged = merge_snapshot_overrides(saved, {"render": {"subtitles": {"template": "neon"}}})
    style = AppConfig.model_validate(merged).render.subtitles
    assert style.template == "neon"
    assert style.back_color is None and style.uppercase and style.highlight_color == "#39FF14"
    assert style.margin_v == 0.3
