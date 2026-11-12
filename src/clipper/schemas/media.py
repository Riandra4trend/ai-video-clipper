"""Source video metadata (Layer 0 evidence produced by the ingest stage)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from clipper.schemas.common import Model


class VideoStreamInfo(Model):
    index: int
    codec: str
    width: int
    height: int
    fps: float
    avg_frame_rate: str
    r_frame_rate: str
    pix_fmt: str | None = None
    rotation: int = 0
    sample_aspect_ratio: str | None = None
    bit_rate: int | None = None
    nb_frames: int | None = None
    duration: float | None = None

    @property
    def display_size(self) -> tuple[int, int]:
        """Frame size after applying rotation metadata (what ffmpeg decodes by default)."""
        if self.rotation % 180 != 0:
            return self.height, self.width
        return self.width, self.height


class AudioStreamInfo(Model):
    index: int
    codec: str
    sample_rate: int
    channels: int
    channel_layout: str | None = None
    bit_rate: int | None = None
    duration: float | None = None


class SourceVideo(Model):
    """Identity + technical metadata of an ingested source video."""

    schema_version: int = 1
    source_id: str = Field(description="First 16 hex chars of the SHA-256 of the file bytes")
    sha256: str
    path: str = Field(description="Absolute path of the file at ingest time")
    file_size: int
    duration: float
    container: str
    video: VideoStreamInfo | None
    audio: AudioStreamInfo | None
    tags: dict[str, str] = Field(default_factory=dict, description="Container tags (title, ...)")
    user_metadata: dict[str, Any] = Field(
        default_factory=dict, description="Metadata supplied by the user (title, guests, ...)"
    )
    ingested_at: datetime

    @property
    def width(self) -> int:
        return self.video.display_size[0] if self.video else 0

    @property
    def height(self) -> int:
        return self.video.display_size[1] if self.video else 0

    @property
    def fps(self) -> float:
        return self.video.fps if self.video else 0.0

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0


class ExtractedAudio(Model):
    """Pointer to the normalized analysis audio track (mono PCM WAV)."""

    path: str = Field(description="Path relative to the stage directory")
    sample_rate: int
    channels: int
    duration: float
    sha256: str
