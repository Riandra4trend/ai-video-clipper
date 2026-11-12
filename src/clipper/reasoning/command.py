"""Generic command backend: plug in any other agent CLI or local model runner.

``reasoning.command.argv`` is a template; placeholders ``{schema_file}``, ``{prompt_file}``
and ``{model}`` are substituted. The prompt (system + task) is sent on stdin unless
``prompt_via_stdin`` is false. Stdout must contain the JSON answer (first JSON object wins).

Example (Gemini CLI):  argv: [gemini, -p, "Answer with JSON matching {schema_file}"]
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from clipper.config import CommandConfig
from clipper.errors import ConfigError
from clipper.reasoning.base import (
    BackendResponse,
    ReasoningBackend,
    ReasoningRequest,
    child_env,
    classify_failure,
    extract_json_object,
    run_cli,
)


class CommandBackend(ReasoningBackend):
    def __init__(self, cfg: CommandConfig) -> None:
        self.cfg = cfg
        self.name = cfg.name

    def available(self) -> tuple[bool, str]:
        if not self.cfg.argv:
            return False, "reasoning.command.argv is empty"
        return True, " ".join(self.cfg.argv)

    def default_model(self) -> str | None:
        return self.cfg.model

    def complete(self, request: ReasoningRequest, workdir: Path) -> BackendResponse:
        if not self.cfg.argv:
            raise ConfigError("reasoning.command.argv must be configured for the command backend")
        run_dir = workdir / f"cmd-{uuid.uuid4().hex[:10]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        schema_file = run_dir / "schema.json"
        prompt_file = run_dir / "prompt.md"
        full_prompt = (
            f"{request.system}\n\nRespond with ONLY a JSON object matching this JSON Schema:\n"
            f"{json.dumps(request.schema)}\n\n{request.prompt}"
        )
        schema_file.write_text(json.dumps(request.schema), encoding="utf-8")
        prompt_file.write_text(full_prompt, encoding="utf-8")
        model = request.model or self.cfg.model or ""
        argv = [
            part.format(schema_file=schema_file, prompt_file=prompt_file, model=model)
            for part in self.cfg.argv
        ]
        proc = run_cli(
            argv,
            stdin=full_prompt if self.cfg.prompt_via_stdin else "",
            cwd=run_dir,
            env=child_env(()),
            timeout=self.cfg.timeout_s,
        )
        if proc.returncode != 0:
            raise classify_failure(
                f"{self.name} exited {proc.returncode}: "
                f"{(proc.stderr or proc.stdout).strip()[-600:]}"
            )
        return BackendResponse(
            data=extract_json_object(proc.stdout), text=proc.stdout, model=model or None
        )
