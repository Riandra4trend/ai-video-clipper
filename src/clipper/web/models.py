"""Browser inputs, validated before downloads or filesystem work."""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


def youtube_url(value: str) -> str:
    text = value.strip()
    if "://" not in text:
        text = "https://" + text
    try:
        url = urlsplit(text)
        port = url.port
    except ValueError as exc:
        raise ValueError("Link YouTube tidak valid.") from exc
    host = (url.hostname or "").lower()
    allowed = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
    if (
        url.scheme not in {"http", "https"}
        or host not in allowed
        or url.username
        or url.password
        or port is not None
    ):
        raise ValueError("Gunakan link video dari youtube.com atau youtu.be.")
    parts = url.path.strip("/").split("/")
    if host == "youtu.be" and len(parts) == 1:
        video_id = parts[0]
    elif url.path == "/watch":
        video_id = parse_qs(url.query).get("v", [""])[0]
    elif len(parts) == 2 and parts[0] in {"shorts", "live", "embed"}:
        video_id = parts[1]
    else:
        video_id = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Masukkan link satu video YouTube, bukan channel atau playlist.")
    return f"https://www.youtube.com/watch?v={video_id}"


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(max_length=1000)
    selection: Literal["ai", "replay", "mixed"] = "mixed"
    aspect: Literal["vertical", "horizontal", "both"] = "vertical"
    sample_minutes: Literal[5] | None = None

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return youtube_url(value)


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stars: int = Field(ge=1, le=5, strict=True)
    comment: str = Field(default="", max_length=2000)

    @field_validator("comment")
    @classmethod
    def strip_comment(cls, value: str) -> str:
        return value.strip()


class BulkFeedbackRequest(FeedbackRequest):
    """One rating for unrated clips or an explicit replacement across the run."""

    include_rated: bool = False
