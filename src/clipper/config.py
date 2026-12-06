"""Configuration: defaults < clipper.yaml < profile YAML < CLI overrides.

Every stage fingerprints only the config slice it reads, so editing e.g. subtitle colors
re-runs rendering only, never transcription.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from clipper.errors import ConfigError
from clipper.schemas.common import Model
from clipper.schemas.context import EditorialProfile
from clipper.schemas.edl import ExportSettings, MusicSpec, SubtitleStyle

DEFAULT_CONFIG_NAME = "clipper.yaml"


class PathsConfig(Model):
    workspace: str = "workspace"
    models_dir: str | None = Field(
        default=None, description="Model cache; default <user cache>/clipper/models"
    )


class ToolsConfig(Model):
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"


class DownloadConfig(Model):
    """URL inputs: YouTube and the other sites yt-dlp supports (cached in <workspace>/downloads)."""

    format: str = Field(default="bv*+ba/b", description="yt-dlp format selector (-f)")
    max_resolution: int = Field(
        default=1080,
        description="Best stream up to this resolution (smaller side; 1080 = 1080p). Clips "
        "render at 1080p: larger sources only sharpen 9:16 crops and slow every stage",
    )
    js_runtime: str = Field(
        default="auto",
        description="JavaScript runtime for YouTube's challenges: auto (first of deno, node, "
        "qjs, bun on PATH), a yt-dlp runtime name, or name:path",
    )


class IngestConfig(Model):
    audio_sample_rate: int = 16000


class VadConfig(Model):
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 300
    speech_pad_ms: int = 100


class AsrConfig(Model):
    model: str = Field(
        default="auto", description="auto = large-v3-turbo on CUDA, small on CPU; or any name"
    )
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = Field(default="auto", description="auto = float16 (cuda) / int8 (cpu)")
    language: str | None = None
    beam_size: int = 5
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    initial_prompt: str | None = None
    vocabulary: list[str] = Field(
        default_factory=list, description="Names/terms appended to the ASR initial prompt"
    )
    alignment: Literal["whisper"] = Field(
        default="whisper",
        description="faster-whisper DTW word timing (WhisperX cannot be installed on "
        "Python 3.14: every release requires Python <3.14 and pins torch~=2.8 or av<16)",
    )
    cpu_threads: int = 0
    drop_logprob_below: float = -1.0
    drop_no_speech_above: float = 0.6
    drop_compression_above: float = 2.4


class DiarizationConfig(Model):
    enabled: bool = True
    backend: Literal["sherpa-onnx", "pyannote"] = "sherpa-onnx"
    num_speakers: int | None = None
    cluster_threshold: float = Field(
        default=0.7, description="FastClustering distance threshold; larger = fewer speakers"
    )
    segmentation_model: str = "sherpa-onnx-pyannote-segmentation-3-0"
    embedding_model: str = Field(
        default="nemo_en_titanet_small.onnx",
        description="Speaker embedding asset; TitaNet-small was the fastest and most accurate "
        "registered model on the TTS dialogue and the ISS sample",
    )
    pyannote_model: str = "pyannote/speaker-diarization-community-1"
    hf_token_env: str = "HF_TOKEN"
    min_duration_on: float = 0.3
    min_duration_off: float = 0.5


class ScenesConfig(Model):
    detector: Literal["adaptive", "content"] = "adaptive"
    threshold: float = Field(default=3.0, description="adaptive: ~3.0, content: ~27")
    min_scene_s: float = 1.0
    keyframe_interval_s: float = 30.0
    keyframe_width: int = 480


class VisionConfig(Model):
    sample_fps: float = 2.0
    dense_fps: float = Field(
        default=8.0, description="Per-clip face analysis rate for framing; 0 = use sparse samples"
    )
    analysis_width: int = 640
    detector: Literal["yunet", "mediapipe"] = "yunet"
    min_face_score: float = 0.6
    mouth_activity: bool = True


class AudioConfig(Model):
    hop_s: float = 0.1
    events: Literal["yamnet", "none"] = "yamnet"
    emphasis_z: float = 2.0
    pitch: bool = True


class StructureConfig(Model):
    min_pause_s: float = 0.35
    paragraph_pause_s: float = 1.5
    max_sentence_s: float = 25.0
    topic_block_sentences: int = 6
    topic_min_sentences: int = 8


class SemanticConfig(Model):
    mode: Literal["auto", "llm", "heuristic"] = "auto"
    max_chunk_chars: int = 48000


class DiscoveryConfig(Model):
    prefilter_count: int = 40
    discovery_count: int = 18
    verify_count: int = 8
    final_count: int | None = Field(default=6, ge=1, description="None = all qualifying clips")
    selection_mode: Literal["ai", "replay", "mixed"] = "ai"
    batch_size: int = 8
    context_before: int = 3
    context_after: int = 2
    max_expansions: int = 2
    expansion_step: int = 4


DEFAULT_WEIGHTS: dict[str, float] = {
    "hook": 0.20,
    "standalone": 0.20,
    "storytelling": 0.20,
    "clarity": 0.15,
    "audience": 0.10,
    "visual": 0.10,
    "novelty": 0.05,
}


class ScoringConfig(Model):
    weights: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    min_final_score: float = Field(default=5.5, description="0..10 after weighting")
    min_standalone: float = 5.0
    max_misrepresentation_risk: float = 0.35
    dedup_overlap: float = Field(
        default=0.25,
        description="Reject a clip when this share of the shorter clip overlaps a better one",
    )
    dedup_text_similarity: float = 0.55
    llm_weight: float = Field(
        default=0.8, description="Blend of LLM criterion scores vs local measurements"
    )

    @model_validator(mode="after")
    def _check_weights(self) -> ScoringConfig:
        from clipper.schemas.candidates import CRITERIA

        unknown = set(self.weights) - set(CRITERIA)
        if unknown:
            raise ValueError(f"unknown scoring criteria: {sorted(unknown)}")
        if any(w < 0 for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("scoring weights must be non-negative with a positive sum")
        return self


ReasoningBackendName = Literal["auto", "claude-code", "codex", "command", "heuristic"]


class ClaudeCodeConfig(Model):
    executable: str | None = Field(default=None, description="None = auto-discover")
    model: str | None = "sonnet"
    effort: str | None = None
    timeout_s: float = 600.0
    allow_api_key: bool = Field(
        default=False,
        description="Pass ANTHROPIC_API_KEY through (pay-as-you-go). Off = subscription login only",
    )
    extra_args: list[str] = Field(default_factory=list)


class CodexConfig(Model):
    executable: str | None = Field(default=None, description="None = auto-discover")
    model: str | None = None
    reasoning_effort: str | None = "medium"
    timeout_s: float = 900.0
    allow_api_key: bool = Field(
        default=False,
        description="Pass OPENAI_API_KEY/CODEX_API_KEY through. Off = ChatGPT login only",
    )
    extra_args: list[str] = Field(default_factory=list)


class CommandConfig(Model):
    name: str = "command"
    argv: list[str] = Field(
        default_factory=list,
        description="Command template; placeholders {schema_file} {prompt_file} {model}",
    )
    prompt_via_stdin: bool = True
    timeout_s: float = 900.0
    model: str | None = None


class ReasoningConfig(Model):
    backend: ReasoningBackendName = "auto"
    claude_code: ClaudeCodeConfig = Field(default_factory=ClaudeCodeConfig)
    codex: CodexConfig = Field(default_factory=CodexConfig)
    command: CommandConfig = Field(default_factory=CommandConfig)
    task_models: dict[str, str] = Field(
        default_factory=dict, description="Per-task model override, e.g. {discovery: haiku}"
    )
    max_calls_per_run: int = Field(
        default=60, description="Non-cached reasoning calls allowed in one pipeline run"
    )
    max_prompt_chars_per_run: int = 1_500_000
    max_parallel: int = 2
    max_repair_attempts: int = 2
    cache: bool = True


class TrackingConfig(Model):
    dead_zone: float = Field(default=0.06, description="Normalized center drift tolerated")
    smoothing_s: float = 0.6
    max_speed: float = Field(default=0.35, description="Max normalized pan per second")
    hold_s: float = Field(default=1.2, description="Min time before switching speaker")
    headroom: float = Field(default=0.12, description="Target eye-line offset above center")


class RenderConfig(Model):
    aspects: list[str] = Field(default_factory=lambda: ["9:16", "16:9"])
    sizes: dict[str, tuple[int, int]] = Field(
        default_factory=lambda: {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080)}
    )
    fps: float | None = Field(default=None, description="None = source fps (capped at 60)")
    pad_start: float = 0.12
    pad_end: float = 0.35
    subtitles: SubtitleStyle = Field(default_factory=SubtitleStyle)
    subtitles_landscape: SubtitleStyle = Field(
        default_factory=lambda: SubtitleStyle(
            font_size=0.06, max_chars_per_line=38, max_lines=2, margin_v=0.08
        )
    )
    title_overlay: bool = True
    title_duration: float = 3.0
    speaker_labels: bool = False
    music: MusicSpec | None = None
    export: ExportSettings = Field(default_factory=ExportSettings)
    portrait_layout: Literal["auto", "crop", "split", "fit"] = "auto"
    landscape_layout: Literal["auto", "preserve", "crop", "fit"] = "auto"
    allow_split: bool = True
    fit_background: Literal["blur", "black"] = "blur"
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    sidecar_subtitles: bool = True

    @model_validator(mode="after")
    def _check_aspects(self) -> RenderConfig:
        for aspect in self.aspects:
            parse_aspect(aspect)
            if aspect not in self.sizes:
                raise ValueError(f"no output size configured for aspect {aspect!r}")
        return self


class QAConfig(Model):
    enabled: bool = True
    asr_verify: bool = True
    asr_verify_model: str = Field(
        default="auto",
        description="Whisper model re-checking burned captions; auto = the transcription model "
        "(large-v3-turbo on CUDA, small on CPU). base misheard 31-84% of fast Indonesian speech "
        "that large-v3-turbo matched within 3-17%",
    )
    max_wer: float = 0.35
    black_min_s: float = 0.25
    silence_db: float = -45.0
    max_silence_s: float = 2.5
    loudness_tolerance: float = 2.0
    min_subject_coverage: float = 0.75
    max_repairs: int = 2


class ReviewConfig(Model):
    require_approval: bool = Field(
        default=False, description="Render only clips explicitly approved by a human"
    )


class AppConfig(Model):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    download: DownloadConfig = Field(default_factory=DownloadConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    scenes: ScenesConfig = Field(default_factory=ScenesConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    structure: StructureConfig = Field(default_factory=StructureConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    qa: QAConfig = Field(default_factory=QAConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    profile: EditorialProfile = Field(default_factory=EditorialProfile)

    @property
    def workspace_dir(self) -> Path:
        return Path(self.paths.workspace).expanduser().resolve()

    @property
    def models_dir(self) -> Path:
        if self.paths.models_dir:
            return Path(self.paths.models_dir).expanduser().resolve()
        return default_cache_dir() / "models"


def default_cache_dir() -> Path:
    if env := os.environ.get("CLIPPER_CACHE_DIR"):
        return Path(env)
    if local := os.environ.get("LOCALAPPDATA"):
        return Path(local) / "clipper"
    return Path.home() / ".cache" / "clipper"


def parse_aspect(aspect: str) -> tuple[int, int]:
    """'9:16' -> (9, 16). Raises ConfigError for malformed values."""
    try:
        w_s, h_s = aspect.split(":")
        w, h = int(w_s), int(h_s)
    except ValueError as exc:
        raise ConfigError(f"invalid aspect ratio {aspect!r}; expected like '9:16'") from exc
    if w <= 0 or h <= 0:
        raise ConfigError(f"invalid aspect ratio {aspect!r}")
    return w, h


ASPECT_ALIASES: dict[str, list[str]] = {
    "vertical": ["9:16"],
    "horizontal": ["16:9"],
    "both": ["9:16", "16:9"],
    "square": ["1:1"],
}


def resolve_aspects(value: str) -> list[str]:
    """Accept 'vertical' | 'horizontal' | 'both' | 'square' | comma list like '9:16,1:1'."""
    out: list[str] = []
    for part in (p.strip() for p in value.split(",")):
        if not part:
            continue
        for aspect in ASPECT_ALIASES.get(part.lower(), [part]):
            parse_aspect(aspect)
            if aspect not in out:
                out.append(aspect)
    if not out:
        raise ConfigError(f"no aspect ratios in {value!r}")
    return out


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (lists are replaced)."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def merge_snapshot_overrides(snapshot: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply overrides to a saved job config, where every field is explicit.

    Switching a subtitle ``template`` must restyle the clip, so the snapshot's look fields
    (the ones a template controls) are dropped unless the override sets them itself.
    """
    from clipper.schemas.edl import SUBTITLE_TEMPLATES

    look_keys = {k for preset in SUBTITLE_TEMPLATES.values() for k in preset}
    merged = deep_merge(snapshot, overrides)
    render_overrides = overrides.get("render") or {}
    for section in ("subtitles", "subtitles_landscape"):
        override = render_overrides.get(section)
        if isinstance(override, dict) and "template" in override:
            target = merged["render"][section]
            for key in look_keys - set(override):
                target.pop(key, None)
    return merged


def parse_set_options(items: list[str]) -> dict[str, Any]:
    """``["render.subtitles.highlight_color=#00FF00", "discovery.final_count=4"]`` -> nested
    override dict. Values are parsed as YAML (numbers, booleans, lists); ``#...`` stays text."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ConfigError(f"--set expects key.path=value, got {item!r}")
        value: Any
        if raw.startswith("#"):
            value = raw
        else:
            try:
                value = yaml.safe_load(raw) if raw else ""
            except yaml.YAMLError:
                value = raw
        node = out
        parts = [p for p in key.strip().split(".") if p]
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"--set {item!r} conflicts with another --set value")
        node[parts[-1]] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def load_profile_data(path: Path) -> dict[str, Any]:
    """A profile file holds EditorialProfile fields under ``profile:`` (or at top level)
    plus optional overrides of other config sections (render, scoring, ...)."""
    data = _read_yaml(path)
    if "profile" not in data:
        section_keys = set(AppConfig.model_fields) - {"profile"}
        profile_part = {k: v for k, v in data.items() if k not in section_keys}
        rest = {k: v for k, v in data.items() if k in section_keys}
        data = {**rest, "profile": profile_part}
    data["profile"].setdefault("name", path.stem)
    return data


def load_config(
    config_path: Path | None = None,
    profile_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    data: dict[str, Any] = {}
    use_local = config_path is None
    if config_path is None and Path(DEFAULT_CONFIG_NAME).is_file():
        config_path = Path(DEFAULT_CONFIG_NAME)
    if config_path is not None:
        data = deep_merge(data, _read_yaml(config_path))
    if use_local and Path("clipper.local.yaml").is_file():
        data = deep_merge(data, _read_yaml(Path("clipper.local.yaml")))
    if profile_path is not None:
        data = deep_merge(data, load_profile_data(profile_path))
    if overrides:
        data = deep_merge(data, overrides)
    try:
        return AppConfig.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"invalid configuration: {exc}") from exc
