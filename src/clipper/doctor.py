"""Environment diagnostics: FFmpeg, GPU, models, agent CLIs and their login state.

Nothing here spends model usage unless ``probe=True`` (one tiny structured call per CLI).
"""

from __future__ import annotations

import importlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from clipper.config import AppConfig
from clipper.errors import ClipperError
from clipper.media.download import js_runtimes
from clipper.media.ffmpeg import find_tools, run
from clipper.reasoning.discovery import find_claude, find_codex
from clipper.smart_app_control import Refusal, explain, find_refusal

# Native modules the pipeline loads; Windows Smart App Control can refuse any of them.
NATIVE_MODULES = (
    "numpy",
    "cv2",
    "av",
    "tokenizers",
    "ctranslate2",
    "onnxruntime",
    "sherpa_onnx",
    "mediapipe",
    "numba",
    "soundfile",
)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def _version_line(exe: str, args: list[str]) -> str:
    try:
        out = subprocess.run([exe, *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"error: {exc}"
    text = (out.stdout or out.stderr).strip().splitlines()
    return text[0] if text else f"exit {out.returncode}"


def check_ffmpeg(cfg: AppConfig) -> list[Check]:
    try:
        tools = find_tools(cfg.tools)
    except ClipperError as exc:
        return [Check("ffmpeg", False, str(exc))]
    checks = [
        Check("ffmpeg", True, f"{_version_line(tools.ffmpeg, ['-version'])} ({tools.ffmpeg})"),
        Check("ffprobe", True, tools.ffprobe),
    ]
    filters = run([tools.ffmpeg, "-hide_banner", "-filters"]).stdout
    needed = ["ass", "loudnorm", "ebur128", "blackdetect", "silencedetect", "sidechaincompress"]
    missing = [f for f in needed if f" {f} " not in filters]
    checks.append(
        Check(
            "ffmpeg filters",
            not missing,
            "all required filters present" if not missing else f"missing: {', '.join(missing)}",
        )
    )
    encoders = run([tools.ffmpeg, "-hide_banner", "-encoders"]).stdout
    checks.append(Check("libx264", " libx264 " in encoders, "H.264 software encoder"))
    checks.append(
        Check("h264_nvenc", " h264_nvenc " in encoders, "NVIDIA encoder (optional, export setting)")
    )
    return checks


def check_gpu() -> Check:
    try:
        from clipper.asr.gpu import prepare_cuda
    except ImportError as exc:
        return Check("cuda (faster-whisper)", False, f"asr.gpu unavailable: {exc}")
    try:
        ok = prepare_cuda()
    except Exception as exc:  # diagnostics must never crash
        return Check("cuda (faster-whisper)", False, f"{type(exc).__name__}: {exc}")
    return Check(
        "cuda (faster-whisper)",
        ok,
        "CTranslate2 sees a CUDA device" if ok else "CPU only (install the 'gpu' extra + driver)",
    )


def check_claude(cfg: AppConfig) -> Check:
    exe = find_claude(cfg.reasoning.claude_code.executable)
    if exe is None:
        return Check("claude-code", False, "not found (install Claude Code, then `claude login`)")
    version = _version_line(str(exe), ["--version"])
    try:
        out = subprocess.run(
            [str(exe), "auth", "status"], capture_output=True, text=True, timeout=30
        )
        status = json.loads(out.stdout)
        logged = bool(status.get("loggedIn"))
        detail = (
            f"{version}; auth={status.get('authMethod')} "
            f"plan={status.get('subscriptionType') or 'n/a'}; {exe}"
        )
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        logged, detail = False, f"{version}; could not read `claude auth status`; {exe}"
    return Check("claude-code", logged, detail)


def codex_models(exe: Path) -> list[str]:
    try:
        out = subprocess.run(
            [str(exe), "debug", "models"], capture_output=True, text=True, timeout=60
        )
        data = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return []
    models = data.get("models", []) if isinstance(data, dict) else data
    return [
        m["slug"]
        for m in models
        if isinstance(m, dict) and m.get("visibility") == "list" and "slug" in m
    ]


def check_codex(cfg: AppConfig) -> Check:
    exe = find_codex(cfg.reasoning.codex.executable)
    if exe is None:
        return Check("codex", False, "not found (install Codex CLI, then `codex login`)")
    version = _version_line(str(exe), ["--version"])
    status = _version_line(str(exe), ["login", "status"])
    models = codex_models(exe)
    configured = cfg.reasoning.codex.model
    detail = f"{version}; {status}; models: {', '.join(models) or 'unknown'}"
    if configured is None:
        detail += "; reasoning.codex.model unset (CLI default model is used)"
    elif models and configured not in models:
        detail += f"; WARNING configured model {configured!r} not in catalog"
    return Check("codex", "Logged in" in status, f"{detail}; {exe}")


def probe_backend(cfg: AppConfig, name: str) -> Check:
    """One tiny real call (spends a little subscription usage)."""
    from clipper.reasoning.base import ReasoningRequest
    from clipper.reasoning.engine import build_backend

    backend = build_backend(cfg.reasoning.model_copy(update={"backend": name}))
    if backend is None:
        return Check(f"probe {name}", False, "backend unavailable")
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    request = ReasoningRequest(
        task="probe",
        system="Reply with JSON only.",
        prompt='Return {"ok": true}.',
        schema=schema,
        model=backend.default_model(),
    )
    try:
        resp = backend.complete(request, cfg.workspace_dir / "llm")
    except ClipperError as exc:
        return Check(f"probe {name}", False, str(exc)[:300])
    ok = bool(resp.data and resp.data.get("ok") is True)
    usage = resp.usage
    return Check(
        f"probe {name}",
        ok,
        f"model={resp.model} in={usage.input_tokens} out={usage.output_tokens}",
    )


def _load_native(name: str) -> None:
    importlib.import_module(name)
    if name == "mediapipe":  # its Tasks library is loaded lazily through ctypes
        from mediapipe.tasks.python.core import mediapipe_c_bindings

        mediapipe_c_bindings.load_raw_library()


def check_native_modules() -> Check:
    refused: list[Refusal] = []
    broken: list[str] = []
    for name in NATIVE_MODULES:
        try:
            _load_native(name)
        except Exception as exc:  # diagnostics must never crash
            refusal = find_refusal(exc, name)
            if refusal is None:
                broken.append(f"{name}: {type(exc).__name__}: {exc}")
            else:
                refused.append(refusal)
    if not refused and not broken:
        return Check("native modules", True, f"all load: {', '.join(NATIVE_MODULES)}")
    if refused:
        broken.append(explain(refused))
    return Check("native modules", False, "\n".join(broken))


def check_downloader(cfg: AppConfig) -> Check:
    """URL inputs: yt-dlp, plus a JavaScript runtime for YouTube's challenges."""
    try:
        from yt_dlp.version import __version__ as ytdlp_version
    except ImportError as exc:
        return Check("yt-dlp (URLs)", False, f"unavailable: {exc}")
    runtimes = js_runtimes(cfg.download.js_runtime)
    if not runtimes:
        return Check(
            "yt-dlp (URLs)",
            False,
            f"{ytdlp_version}; YouTube needs a JavaScript runtime: install Node.js >= 22 or "
            "Deno >= 2.3",
        )
    name, opts = next(iter(runtimes.items()))
    exe = opts.get("path") or name
    return Check(
        "yt-dlp (URLs)",
        True,
        f"{ytdlp_version}; YouTube challenges via {name} {_version_line(exe, ['--version'])}",
    )


def run_doctor(cfg: AppConfig, probe: bool = False) -> list[Check]:
    checks = [
        Check("python", True, f"{sys.version.split()[0]} on {platform.platform()}"),
        *check_ffmpeg(cfg),
        check_gpu(),
        check_native_modules(),
        check_downloader(cfg),
        Check("models dir", True, str(cfg.models_dir)),
        Check("workspace", True, str(cfg.workspace_dir)),
        check_claude(cfg),
        check_codex(cfg),
    ]
    if probe:
        for c in list(checks):
            if c.name in {"claude-code", "codex"} and c.ok:
                checks.append(probe_backend(cfg, c.name))
    return checks
