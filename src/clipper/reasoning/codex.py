"""Codex backend: ``codex exec --json --output-schema schema.json -o last.json -``.

Uses the unmodified ``codex`` binary and its saved login (``codex login`` with a ChatGPT
plan). ``OPENAI_API_KEY``/``CODEX_API_KEY`` are stripped unless ``allow_api_key`` is set.
Runs read-only, ephemeral, outside git (``--skip-git-repo-check``) in an empty work dir.
Codex has no system-prompt flag, so the system text is prepended to the prompt.
"""

from __future__ import annotations

import contextlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any

from clipper.config import CodexConfig
from clipper.errors import ReasoningError
from clipper.reasoning.base import (
    BackendResponse,
    ReasoningBackend,
    ReasoningRequest,
    child_env,
    classify_failure,
    extract_json_object,
    run_cli,
)
from clipper.reasoning.discovery import find_codex
from clipper.schemas.usage import TokenUsage

log = logging.getLogger(__name__)


def parse_events(stdout: str) -> tuple[list[dict[str, Any]], TokenUsage, list[str], str]:
    """Return (events, usage, error messages, last agent message text) from JSONL output."""
    events: list[dict[str, Any]] = []
    usage = TokenUsage()
    errors: list[str] = []
    last_message = ""
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        events.append(event)
        etype = event.get("type")
        if etype == "turn.completed":
            u = event.get("usage") or {}
            usage = TokenUsage(
                input_tokens=u.get("input_tokens"),
                output_tokens=u.get("output_tokens"),
                cached_input_tokens=u.get("cached_input_tokens"),
                reasoning_tokens=u.get("reasoning_output_tokens"),
            )
        elif etype == "error":
            errors.append(str(event.get("message", "")))
        elif etype == "turn.failed":
            err = event.get("error") or {}
            errors.append(str(err.get("message", "turn failed")))
        elif etype == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message":
                last_message = str(item.get("text", ""))
    return events, usage, errors, last_message


class CodexBackend(ReasoningBackend):
    name = "codex"

    def __init__(self, cfg: CodexConfig) -> None:
        self.cfg = cfg
        self.executable = find_codex(cfg.executable)

    def available(self) -> tuple[bool, str]:
        if self.executable is None:
            return False, "codex executable not found (install Codex CLI or set its path)"
        return True, str(self.executable)

    def default_model(self) -> str | None:
        return self.cfg.model

    def complete(self, request: ReasoningRequest, workdir: Path) -> BackendResponse:
        if self.executable is None:
            raise ReasoningError(self.available()[1])
        run_dir = workdir / f"codex-{uuid.uuid4().hex[:10]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        schema_file = run_dir / "schema.json"
        out_file = run_dir / "last_message.json"
        schema_file.write_text(json.dumps(request.schema), encoding="utf-8")
        argv = [
            str(self.executable),
            "exec",
            "--json",
            "--output-schema",
            str(schema_file),
            "-o",
            str(out_file),
            "--skip-git-repo-check",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--color",
            "never",
            "-C",
            str(run_dir),
        ]
        model = request.model or self.cfg.model
        if model:
            argv += ["-m", model]
        if self.cfg.reasoning_effort:
            argv += ["-c", f'model_reasoning_effort="{self.cfg.reasoning_effort}"']
        for image in request.images:
            argv += ["-i", str(image)]
        argv += [*self.cfg.extra_args, "-"]
        prompt = (
            f"{request.system}\n\nDo not run shell commands or edit files; answer only with the "
            f"JSON object required by the output schema.\n\n{request.prompt}"
        )
        strip = () if self.cfg.allow_api_key else ("OPENAI_API_KEY", "CODEX_API_KEY")
        try:
            proc = run_cli(
                argv, stdin=prompt, cwd=run_dir, env=child_env(strip), timeout=self.cfg.timeout_s
            )
            _, usage, errors, last_message = parse_events(proc.stdout)
            text = out_file.read_text(encoding="utf-8") if out_file.is_file() else last_message
        finally:
            for f in (schema_file, out_file):
                f.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                run_dir.rmdir()
        if errors and not text.strip():
            message = "; ".join(e for e in errors if e)
            if "not supported when using Codex with a ChatGPT account" in message:
                message += (
                    " -> set reasoning.codex.model to a model listed by `codex debug models` "
                    "(e.g. via `clipper doctor`)"
                )
            raise classify_failure(f"codex error: {message}")
        if proc.returncode != 0 and not text.strip():
            raise classify_failure(f"codex exited {proc.returncode}: {proc.stderr.strip()[-600:]}")
        return BackendResponse(data=extract_json_object(text), text=text, usage=usage, model=model)
