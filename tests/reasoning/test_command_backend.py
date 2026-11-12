"""The generic ``command`` backend drives any CLI: argv placeholders, prompt on stdin, schema
file on disk, first JSON object on (possibly noisy) stdout."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from clipper.config import CommandConfig, ReasoningConfig
from clipper.errors import ReasoningError
from clipper.reasoning.command import CommandBackend
from clipper.reasoning.engine import ReasoningEngine
from clipper.schemas.common import LenientModel
from clipper.storage.db import Registry

FAKE_CLI = """
import json, sys
schema = json.load(open(sys.argv[1], encoding="utf-8"))
prompt = sys.stdin.read()
assert "verdict" in schema["properties"], schema
assert "Rate this clip" in prompt and sys.argv[2] == "fake-model"
print("loading model... done")
print(json.dumps({"verdict": "approve", "score": 7.5}))
"""


class Answer(LenientModel):
    verdict: str
    score: float


def _engine(tmp_path: Path, argv: list[str]) -> ReasoningEngine:
    cfg = CommandConfig(name="fake-cli", argv=argv, model="fake-model", timeout_s=60)
    return ReasoningEngine(
        ReasoningConfig(backend="command", command=cfg),
        Registry(tmp_path / "db.sqlite"),
        job_id="j",
        source_id="s",
        workdir=tmp_path / "work",
        backend=CommandBackend(cfg),
    )


def test_command_backend_round_trip(tmp_path: Path) -> None:
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI, encoding="utf-8")
    engine = _engine(tmp_path, [sys.executable, str(script), "{schema_file}", "{model}"])
    result = engine.call("verify", "You are an editor.", "Rate this clip.", Answer)
    assert result.value == Answer(verdict="approve", score=7.5)
    assert engine.backend_name == "fake-cli"


def test_command_failure_surfaces_stderr(tmp_path: Path) -> None:
    argv = [sys.executable, "-c", "import sys; sys.stderr.write('model not found'); sys.exit(3)"]
    engine = _engine(tmp_path, argv)
    with pytest.raises(ReasoningError, match="model not found"):
        engine.call("verify", "sys", "prompt", Answer)
