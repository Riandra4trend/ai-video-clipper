"""Locate officially distributed agent CLIs (never modified, never re-implemented).

Search order: explicit config path -> PATH -> standard per-user install locations
(native installers, npm global, IDE-extension bundled binaries, Codex desktop app).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def _home() -> Path:
    return Path(os.environ.get("USERPROFILE") or Path.home())


def _newest(paths: list[Path]) -> Path | None:
    existing = [p for p in paths if p.is_file()]
    if not existing:
        return None
    return max(existing, key=lambda p: p.stat().st_mtime)


def _from_config_or_path(configured: str | None, names: list[str]) -> Path | None:
    if configured:
        p = Path(configured).expanduser()
        if p.is_file():
            return p
        which = shutil.which(configured)
        return Path(which) if which else None
    for name in names:
        which = shutil.which(name)
        if which and not which.lower().endswith((".cmd", ".bat", ".ps1")):
            return Path(which)
    return None


def find_claude(configured: str | None) -> Path | None:
    found = _from_config_or_path(configured, ["claude"])
    if found or configured:
        return found
    home = _home()
    candidates = [home / ".local" / "bin" / "claude.exe", home / ".local" / "bin" / "claude"]
    for ide in (".vscode", ".vscode-insiders", ".cursor", ".windsurf"):
        candidates += list(
            (home / ide / "extensions").glob(
                "anthropic.claude-code-*/resources/native-binary/claude*"
            )
        )
    return _newest([c for c in candidates if c.suffix.lower() in {".exe", ""}])


def find_codex(configured: str | None) -> Path | None:
    found = _from_config_or_path(configured, ["codex"])
    if found or configured:
        return found
    home = _home()
    local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    candidates = list((local / "OpenAI" / "Codex" / "bin").glob("*/codex.exe"))
    for ide in (".vscode", ".vscode-insiders", ".cursor", ".windsurf"):
        candidates += list(
            (home / ide / "extensions").glob("openai.chatgpt-*/bin/windows-x86_64/codex.exe")
        )
    return _newest(candidates)
