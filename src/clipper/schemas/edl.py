"""Editing decision lists.

The LLM never edits video. It produces decisions that become an ``EDL``; deterministic
code turns the EDL into framing plans and FFmpeg renders.

Framing geometry
----------------
``CropKey.cx/cy`` are the normalized center of the crop window in the source display frame.
``zoom`` = 1.0 is the largest window of the panel's aspect that fits inside the source frame;
``zoom`` > 1 shrinks the window (punch-in). The renderer linearly interpolates keys inside a
layout segment and switches instantly at segment boundaries (hard cuts).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from clipper.schemas.common import Model

# ---------------------------------------------------------------- styles / export

# Look-only presets (no sizes/margins/line limits, so one template suits every aspect).
# A template fills fields the user did not set explicitly; explicit settings always win.
SUBTITLE_TEMPLATES: dict[str, dict[str, Any]] = {
    "bold-pop": {
        "bold": True,
        "uppercase": False,
        "primary_color": "#FFFFFF",
        "highlight_color": "#FFD400",
        "outline_color": "#000000",
        "outline": 0.08,
        "shadow": 0.0,
        "back_color": None,
        "word_highlight": True,
    },
    "clean": {
        "bold": False,
        "uppercase": False,
        "primary_color": "#FFFFFF",
        "highlight_color": "#FFFFFF",
        "outline_color": "#000000",
        "outline": 0.04,
        "shadow": 0.05,
        "back_color": None,
        "word_highlight": False,
    },
    "boxed": {
        "bold": True,
        "uppercase": False,
        "primary_color": "#FFFFFF",
        "highlight_color": "#FFD400",
        "outline_color": "#000000",
        "outline": 0.0,
        "shadow": 0.0,
        "back_color": "#000000",
        "word_highlight": True,
    },
    "neon": {
        "bold": True,
        "uppercase": True,
        "primary_color": "#FFFFFF",
        "highlight_color": "#39FF14",
        "outline_color": "#000000",
        "outline": 0.1,
        "shadow": 0.0,
        "back_color": None,
        "word_highlight": True,
    },
}
_HEX_RE = r"^#[0-9A-Fa-f]{6}$"


class SubtitleStyle(Model):
    enabled: bool = True
    template: str = Field(
        default="bold-pop", description=f"Look preset: {', '.join(SUBTITLE_TEMPLATES)}"
    )
    font: str = "Arial"
    font_size: float = Field(
        default=0.055, description="Font size as a fraction of output height (portrait scaled)"
    )
    bold: bool = True
    uppercase: bool = False
    primary_color: str = Field(default="#FFFFFF", pattern=_HEX_RE, description="#RRGGBB")
    highlight_color: str = Field(default="#FFD400", pattern=_HEX_RE, description="Active word")
    outline_color: str = Field(default="#000000", pattern=_HEX_RE)
    outline: float = Field(default=0.08, description="Outline width as a fraction of font size")
    shadow: float = Field(default=0.0, description="Shadow depth as a fraction of font size")
    back_color: str | None = Field(
        default=None, pattern=_HEX_RE, description="Opaque box color, None = no box"
    )
    word_highlight: bool = True
    max_chars_per_line: int = 22
    max_lines: int = 2
    max_caption_s: float = 2.6
    position: Literal["bottom", "middle", "top"] = "bottom"
    margin_v: float = Field(
        default=0.22, description="Distance from the anchored edge, fraction of output height"
    )
    fonts_dir: str | None = Field(default=None, description="Directory with custom font files")

    @model_validator(mode="before")
    @classmethod
    def _apply_template(cls, data: Any) -> Any:
        if isinstance(data, dict) and "template" in data:
            preset = SUBTITLE_TEMPLATES.get(str(data["template"]))
            if preset is None:
                raise ValueError(
                    f"unknown subtitle template {data['template']!r}; "
                    f"choose from {', '.join(SUBTITLE_TEMPLATES)}"
                )
            return {**preset, **data}
        return data


class TitleOverlay(Model):
    text: str
    start: float = 0.0
    duration: float = 3.0
    position: Literal["top", "middle"] = "top"
    font: str = "Arial"
    font_size: float = 0.05
    primary_color: str = "#FFFFFF"
    back_color: str | None = "#000000"


class MusicSpec(Model):
    path: str
    volume_db: float = -20.0
    duck: bool = Field(default=True, description="Sidechain-duck the music under speech")
    fade_s: float = 1.0


class ExportSettings(Model):
    container: Literal["mp4"] = "mp4"
    video_codec: Literal["libx264", "h264_nvenc", "libx265", "hevc_nvenc"] = "libx264"
    crf: int = Field(default=20, description="libx264/libx265 CRF or NVENC CQ")
    preset: str = "medium"
    pix_fmt: str = "yuv420p"
    audio_codec: Literal["aac"] = "aac"
    audio_bitrate: str = "192k"
    audio_sample_rate: int = 48000
    loudness_lufs: float = -14.0
    true_peak_db: float = -1.5
    loudness_range: float = 11.0
    normalize_audio: bool = True


# ---------------------------------------------------------------- framing

LayoutKind = Literal["crop", "split", "fit", "full"]


class CropKey(Model):
    t: float = Field(description="Clip-relative seconds")
    cx: float
    cy: float
    zoom: float = 1.0


class Panel(Model):
    path: list[CropKey]
    track: int | None = Field(default=None, description="FaceTrack followed by this panel")
    dest: tuple[float, float, float, float] = Field(
        description="Normalized placement in the output frame: x, y, w, h"
    )


class LayoutSegment(Model):
    start: float = Field(description="Clip-relative seconds")
    end: float
    layout: LayoutKind
    panels: list[Panel] = Field(default_factory=list)
    reason: str = ""


class FramingPlan(Model):
    clip_id: str
    aspect: str
    width: int
    height: int
    method: Literal["face_track", "center", "preserve", "manual"]
    segments: list[LayoutSegment]
    subject_coverage: float = Field(
        description="Share of speech time the active speaker's face is fully inside the frame"
    )
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- EDL


class FramingSet(Model):
    schema_version: int = 1
    plans: list[FramingPlan]

    def get(self, clip_id: str, aspect: str) -> FramingPlan | None:
        return next((p for p in self.plans if p.clip_id == clip_id and p.aspect == aspect), None)


class SubtitleWord(Model):
    text: str
    start: float = Field(description="Clip-relative seconds")
    end: float
    speaker: str | None = None
    source_word: int = Field(description="Index into Transcript.words")


class ClipSpeaker(Model):
    label: str
    display_name: str | None = None
    share: float = Field(description="Share of clip speech time")
    face_track: int | None = None


class BrollSuggestion(Model):
    start: float = Field(description="Clip-relative seconds")
    end: float
    query: str
    reason: str


class EvidenceRefs(Model):
    candidate_id: str | None = None
    sentence_ids: tuple[int, int]
    topic_ids: list[str] = Field(default_factory=list)
    unit_ids: list[str] = Field(default_factory=list)
    scene_ids: list[int] = Field(default_factory=list)
    keyframe_times: list[float] = Field(default_factory=list)
    audio_event_ids: list[int] = Field(default_factory=list)
    llm_calls: list[str] = Field(default_factory=list, description="LLM cache keys used")


class RenderSpec(Model):
    aspect: str
    width: int
    height: int
    fps: float
    framing: FramingPlan | None = None
    subtitles: SubtitleStyle
    title: TitleOverlay | None = None
    speaker_labels: bool = False
    music: MusicSpec | None = None
    export: ExportSettings
    output: str | None = Field(default=None, description="Exported MP4, relative to job dir")
    qa_passed: bool | None = None
    qa_issues: list[str] = Field(default_factory=list)


ClipStatus = Literal["approved", "pending", "rejected"]


class ClipEDL(Model):
    clip_id: str
    rank: int
    status: ClipStatus
    decision_source: Literal["llm", "heuristic", "human"]
    source_sha256: str
    source_path: str
    start: float = Field(description="Source seconds, includes lead-in padding")
    end: float = Field(description="Source seconds, includes tail padding")
    content_start: float = Field(description="First spoken word start")
    content_end: float = Field(description="Last spoken word end")
    sentence_start: int
    sentence_end: int
    transcript: str
    words: list[SubtitleWord]
    speakers: list[ClipSpeaker]
    title: str
    hook_text: str = ""
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    editing_instructions: list[str] = Field(default_factory=list)
    broll: list[BrollSuggestion] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    final_score: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    evidence: EvidenceRefs
    renders: list[RenderSpec] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


class EDL(Model):
    schema_version: int = 1
    job_id: str
    source_id: str
    profile: str
    clips: list[ClipEDL]
