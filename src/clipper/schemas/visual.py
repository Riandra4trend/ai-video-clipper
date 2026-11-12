"""Visual evidence: scenes, keyframes, faces, tracks, shot composition.

Face geometry is normalized to the *display* frame (rotation applied):
``x, y`` = top-left corner, ``w, h`` = size, all in [0, 1].
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from clipper.schemas.common import Model


class Scene(Model):
    i: int
    start: float
    end: float


class Keyframe(Model):
    t: float
    scene: int
    path: str = Field(description="JPEG path relative to the scenes stage directory")
    width: int
    height: int
    sharpness: float = Field(description="Variance of Laplacian (higher = sharper)")
    reason: Literal["scene", "periodic"]


class SceneAnalysis(Model):
    schema_version: int = 1
    detector: str
    threshold: float
    scenes: list[Scene]
    keyframes: list[Keyframe]


class FaceDet(Model):
    """One face in one sampled frame."""

    track: int = Field(description="Track id (FaceTrack.id); -1 when untracked")
    x: float
    y: float
    w: float
    h: float
    score: float
    mouth: float | None = Field(
        default=None, description="Mouth openness 0..1 (MediaPipe jawOpen) when available"
    )

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


class FrameSample(Model):
    t: float
    faces: list[FaceDet] = Field(default_factory=list)
    active_track: int | None = Field(
        default=None, description="Track estimated to be speaking at this instant"
    )


class FaceTrack(Model):
    id: int
    start: float
    end: float
    n_obs: int
    cx: float = Field(description="Mean normalized center x")
    cy: float = Field(description="Mean normalized center y")
    w: float = Field(description="Mean normalized width")
    h: float = Field(description="Mean normalized height")
    speaking_score: float = Field(
        default=0.0, description="0..1 share of observations judged as speaking"
    )
    speaker: str | None = Field(default=None, description="Diarization label mapped to this face")
    speaker_confidence: float | None = None


ShotType = Literal["closeup", "medium", "wide", "multi", "screen", "empty"]


class ShotInfo(Model):
    scene: int
    shot_type: ShotType
    face_count: int = Field(description="Most common number of faces in the scene")
    max_face_h: float = Field(description="Largest normalized face height seen")
    screen_score: float = Field(description="0..1 likelihood of slides/screen/text content")
    motion: float = Field(description="Mean absolute frame difference 0..1")
    tracks: list[int] = Field(default_factory=list)


class VisualAnalysis(Model):
    schema_version: int = 1
    sample_fps: float
    analysis_width: int
    analysis_height: int
    detector: str
    landmarker: bool = Field(description="True when mouth activity was measured")
    samples: list[FrameSample]
    tracks: list[FaceTrack]
    shots: list[ShotInfo]
