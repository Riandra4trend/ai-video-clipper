from __future__ import annotations

from pathlib import Path

import pytest

from clipper.config import load_config, resolve_aspects
from clipper.errors import ConfigError


def test_aspect_aliases_and_custom_ratios() -> None:
    assert resolve_aspects("both") == ["9:16", "16:9"]
    assert resolve_aspects("vertical, 1:1, 9:16") == ["9:16", "1:1"]
    with pytest.raises(ConfigError):
        resolve_aspects("tall")


def test_profile_file_merges_over_config_and_cli_wins(tmp_path: Path) -> None:
    config = tmp_path / "clipper.yaml"
    config.write_text("render:\n  aspects: ['16:9']\nprofile:\n  tone: calm\n", encoding="utf-8")
    profile = tmp_path / "science.yaml"
    profile.write_text(
        "target_audience: space fans\nclip_duration: {min: 15, max: 45}\n"
        "scoring:\n  weights: {hook: 0.5, standalone: 0.5}\n",
        encoding="utf-8",
    )
    cfg = load_config(config, profile, {"profile": {"tone": "playful"}})
    assert cfg.profile.name == "science"
    assert cfg.profile.target_audience == "space fans"
    assert cfg.profile.tone == "playful"
    assert cfg.profile.clip_duration.min == 15 and cfg.profile.clip_duration.max == 45
    assert cfg.render.aspects == ["16:9"]
    assert cfg.scoring.weights == {"hook": 0.5, "standalone": 0.5}


def test_invalid_settings_are_rejected_with_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(None, None, {"scoring": {"weights": {"virality": 1.0}}})
    with pytest.raises(ConfigError):
        load_config(None, None, {"render": {"aspects": ["4:5"]}})
    with pytest.raises(ConfigError):
        load_config(None, None, {"reasoning": {"backend": "gpt-api"}})


def test_local_machine_config_overlays_defaults_but_not_explicit_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "clipper.yaml"
    config.write_text("asr:\n  model: base\n")
    (tmp_path / "clipper.local.yaml").write_text("asr:\n  model: small\n")
    assert load_config().asr.model == "small"
    assert load_config(config).asr.model == "base"
