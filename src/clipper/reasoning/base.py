"""Backend-neutral reasoning interface.

A backend turns (system, prompt, JSON schema) into a JSON object plus usage numbers.
Backends never see video: Python sends compact, evidence-referenced text and validates
every answer against a Pydantic model (see ``engine.py``).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clipper.errors import QuotaExceededError, ReasoningError
from clipper.schemas.usage import TokenUsage


@dataclass(frozen=True)
class ReasoningRequest:
    task: str
    system: str
    prompt: str
    schema: dict[str, Any]
    model: str | None = None
    images: tuple[Path, ...] = ()


@dataclass
class BackendResponse:
    data: dict[str, Any] | None
    text: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str | None = None


QUOTA_PATTERNS = re.compile(
    r"(usage limit|rate limit|rate_limit|limit reached|quota|too many requests|\b429\b|"
    r"hit your .*limit|out of credits|credit balance)",
    re.IGNORECASE,
)
TRANSIENT_PATTERNS = re.compile(
    r"(overloaded|\b5\d\d\b|timed? ?out|temporarily unavailable|connection (reset|error)|"
    r"ECONNRESET|server_error)",
    re.IGNORECASE,
)


class TransientBackendError(ReasoningError):
    """Worth retrying after a short delay (overload, 5xx, network)."""


def classify_failure(message: str, reset_hint: str | None = None) -> ReasoningError:
    if QUOTA_PATTERNS.search(message):
        return QuotaExceededError(message.strip()[:500], reset_hint)
    if TRANSIENT_PATTERNS.search(message):
        return TransientBackendError(message.strip()[:500])
    return ReasoningError(message.strip()[:1000])


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse ``text`` as JSON, or the first balanced ``{...}`` block inside it."""
    text = text.strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [text]
    if fenced:
        candidates.insert(0, fenced.group(1))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for pos in range(start, len(text)):
            ch = text[pos]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : pos + 1])
                    except json.JSONDecodeError:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


def child_env(strip: tuple[str, ...]) -> dict[str, str]:
    """Environment for agent CLIs with API-key variables removed (subscription auth only)."""
    return {k: v for k, v in os.environ.items() if k not in strip}


def run_cli(
    argv: list[str],
    *,
    stdin: str,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            env=env,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ReasoningError(f"cannot execute {argv[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TransientBackendError(f"{Path(argv[0]).name} timed out after {timeout:.0f}s") from exc


class ReasoningBackend(ABC):
    name: str

    @abstractmethod
    def available(self) -> tuple[bool, str]:
        """(usable, human-readable detail) without spending any model usage."""

    @abstractmethod
    def default_model(self) -> str | None: ...

    @abstractmethod
    def complete(self, request: ReasoningRequest, workdir: Path) -> BackendResponse:
        """Run one request. Raise QuotaExceededError / TransientBackendError / ReasoningError."""
