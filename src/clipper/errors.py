"""Exception hierarchy. CLI maps these to readable messages and exit codes."""

from __future__ import annotations


class ClipperError(Exception):
    """Base class for expected, user-facing failures."""


class ConfigError(ClipperError):
    pass


class ToolNotFoundError(ClipperError):
    """A required external binary (ffmpeg, ffprobe, agent CLI) is missing."""


class MediaError(ClipperError):
    """FFmpeg/FFprobe failed or the media is unusable."""


class StageError(ClipperError):
    def __init__(self, stage: str, message: str) -> None:
        super().__init__(f"[{stage}] {message}")
        self.stage = stage


class ModelDownloadError(ClipperError):
    pass


class ReasoningError(ClipperError):
    """The reasoning backend failed (process error, timeout, unparseable output)."""


class ReasoningValidationError(ReasoningError):
    """The backend answered but the answer never matched the schema after repairs."""


class QuotaExceededError(ReasoningError):
    """Subscription usage limit / rate limit reached. Work is resumable later."""

    def __init__(self, message: str, reset_hint: str | None = None) -> None:
        super().__init__(message)
        self.reset_hint = reset_hint


class BudgetExceededError(ReasoningError):
    """The per-job reasoning budget configured by the user is exhausted."""
