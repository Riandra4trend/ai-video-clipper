"""Reasoning engine: backend selection, response caching, schema validation with bounded
repair, usage accounting, budgets, quota handling and bounded parallelism.

Every logical call is identified by ``sha256(backend, model, task, system, prompt, schema)``.
Validated answers are cached in SQLite, so re-running a stage (or a whole job after a
crash/usage-limit stop) never pays twice for the same question.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from clipper.config import ReasoningConfig
from clipper.errors import (
    BudgetExceededError,
    ClipperError,
    QuotaExceededError,
    ReasoningError,
    ReasoningValidationError,
)
from clipper.reasoning.base import ReasoningBackend, ReasoningRequest, TransientBackendError
from clipper.reasoning.schema_utils import strict_json_schema
from clipper.schemas.usage import CallStatus, LLMCallRecord, TokenUsage
from clipper.storage.db import Registry
from clipper.storage.io import canonical_json, sha256_text

log = logging.getLogger(__name__)

ENGINE_VERSION = "1"
HEURISTIC = "heuristic"
TRANSIENT_DELAYS_S = (5.0, 20.0)


def estimate_tokens(chars: int) -> int:
    return max(1, round(chars / 4))


@dataclass
class CallResult[T: BaseModel]:
    value: T
    key: str
    cache_hit: bool
    usage: TokenUsage
    attempts: int
    model: str | None


def _sum_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    def add(x: Any, y: Any) -> Any:
        if x is None:
            return y
        if y is None:
            return x
        return x + y

    return TokenUsage(
        input_tokens=add(a.input_tokens, b.input_tokens),
        output_tokens=add(a.output_tokens, b.output_tokens),
        cached_input_tokens=add(a.cached_input_tokens, b.cached_input_tokens),
        reasoning_tokens=add(a.reasoning_tokens, b.reasoning_tokens),
        cost_usd=add(a.cost_usd, b.cost_usd),
    )


def _format_validation(exc: ValidationError) -> list[str]:
    out = []
    for err in exc.errors()[:12]:
        loc = ".".join(str(p) for p in err.get("loc", ()))
        out.append(f"{loc or '<root>'}: {err.get('msg')}")
    return out


def build_backend(cfg: ReasoningConfig) -> ReasoningBackend | None:
    """Instantiate the configured backend; None means heuristic (no LLM)."""
    from clipper.reasoning.claude_code import ClaudeCodeBackend
    from clipper.reasoning.codex import CodexBackend
    from clipper.reasoning.command import CommandBackend

    name = cfg.backend
    if name == HEURISTIC:
        return None
    if name == "claude-code":
        return ClaudeCodeBackend(cfg.claude_code)
    if name == "codex":
        return CodexBackend(cfg.codex)
    if name == "command":
        return CommandBackend(cfg.command)
    for backend in (ClaudeCodeBackend(cfg.claude_code), CodexBackend(cfg.codex)):
        ok, _ = backend.available()
        if ok:
            return backend
    log.warning("no agent CLI found (claude/codex); using the heuristic (no-LLM) editor")
    return None


class ReasoningEngine:
    def __init__(
        self,
        cfg: ReasoningConfig,
        db: Registry,
        *,
        job_id: str | None,
        source_id: str | None,
        workdir: Path,
        backend: ReasoningBackend | str | None = "build",
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.job_id = job_id
        self.source_id = source_id
        self.workdir = workdir
        self._backend: ReasoningBackend | None = (
            build_backend(cfg) if isinstance(backend, str) else backend
        )
        if self._backend is not None:
            ok, detail = self._backend.available()
            if not ok:
                raise ReasoningError(f"reasoning backend {self._backend.name!r}: {detail}")
        self._lock = threading.Lock()
        self.calls_made = 0
        self.prompt_chars = 0

    # ------------------------------------------------------------ identity

    @property
    def is_llm(self) -> bool:
        return self._backend is not None

    @property
    def backend_name(self) -> str:
        return self._backend.name if self._backend else HEURISTIC

    def model_for(self, task: str) -> str | None:
        if self._backend is None:
            return None
        return self.cfg.task_models.get(task) or self._backend.default_model()

    def identity(self, task: str) -> dict[str, Any]:
        """Fingerprint material: which reasoner answers ``task``."""
        return {"backend": self.backend_name, "model": self.model_for(task)}

    # ------------------------------------------------------------ calls

    def _key(self, task: str, model: str | None, system: str, prompt: str, schema: Any) -> str:
        return sha256_text(
            canonical_json(
                {
                    "v": ENGINE_VERSION,
                    "backend": self.backend_name,
                    "model": model,
                    "task": task,
                    "system": system,
                    "prompt": prompt,
                    "schema": schema,
                }
            )
        )

    def _record(
        self,
        *,
        key: str,
        task: str,
        model: str | None,
        chars: int,
        usage: TokenUsage,
        duration: float,
        cache_hit: bool,
        attempts: int,
        status: CallStatus,
        error: str | None = None,
    ) -> None:
        self.db.record_llm_call(
            LLMCallRecord(
                key=key,
                job_id=self.job_id,
                source_id=self.source_id,
                task=task,
                backend=self.backend_name,
                model=model,
                prompt_chars=chars,
                est_prompt_tokens=estimate_tokens(chars),
                usage=usage,
                duration_s=round(duration, 3),
                cache_hit=cache_hit,
                attempts=attempts,
                status=status,
                error=error,
                created_at=datetime.now(UTC),
            )
        )

    def _reserve_budget(self, chars: int) -> None:
        with self._lock:
            if self.calls_made + 1 > self.cfg.max_calls_per_run:
                raise BudgetExceededError(
                    f"reasoning budget exhausted: {self.calls_made} calls this run "
                    f"(reasoning.max_calls_per_run={self.cfg.max_calls_per_run})"
                )
            if self.prompt_chars + chars > self.cfg.max_prompt_chars_per_run:
                raise BudgetExceededError(
                    f"reasoning budget exhausted: {self.prompt_chars + chars} prompt chars "
                    f"(reasoning.max_prompt_chars_per_run={self.cfg.max_prompt_chars_per_run})"
                )
            self.calls_made += 1
            self.prompt_chars += chars

    def call[M: BaseModel](
        self,
        task: str,
        system: str,
        prompt: str,
        response_model: type[M],
        *,
        validate: Callable[[M], list[str]] | None = None,
        images: Sequence[Path] = (),
    ) -> CallResult[M]:
        if self._backend is None:
            raise ClipperError(f"task {task!r} needs an LLM backend; engine is heuristic")
        schema = strict_json_schema(response_model)
        model = self.model_for(task)
        key = self._key(task, model, system, prompt, schema)

        if self.cfg.cache:
            cached = self.db.cache_get(key)
            if cached is not None:
                data, usage_raw = cached
                try:
                    value = response_model.model_validate(data)
                    problems = validate(value) if validate else []
                except ValidationError:
                    problems = ["cached answer no longer validates"]
                if not problems:
                    usage = TokenUsage.model_validate(usage_raw) if usage_raw else TokenUsage()
                    self._record(
                        key=key,
                        task=task,
                        model=model,
                        chars=len(system) + len(prompt),
                        usage=TokenUsage(),
                        duration=0.0,
                        cache_hit=True,
                        attempts=0,
                        status="ok",
                    )
                    return CallResult(value, key, True, usage, 0, model)

        total = TokenUsage()
        attempts = 0
        current_prompt = prompt
        last_errors: list[str] = []
        started = time.perf_counter()
        chars_total = 0
        max_attempts = 1 + max(0, self.cfg.max_repair_attempts)
        while attempts < max_attempts:
            attempts += 1
            chars = len(system) + len(current_prompt)
            try:
                self._reserve_budget(chars)
            except BudgetExceededError as exc:
                self._record(
                    key=key,
                    task=task,
                    model=model,
                    chars=chars_total,
                    usage=total,
                    duration=time.perf_counter() - started,
                    cache_hit=False,
                    attempts=attempts - 1,
                    status="budget",
                    error=str(exc),
                )
                raise
            chars_total += chars
            request = ReasoningRequest(
                task=task,
                system=system,
                prompt=current_prompt,
                schema=schema,
                model=model,
                images=tuple(images),
            )
            try:
                response = self._complete_with_retry(request)
            except QuotaExceededError as exc:
                self._record(
                    key=key,
                    task=task,
                    model=model,
                    chars=chars_total,
                    usage=total,
                    duration=time.perf_counter() - started,
                    cache_hit=False,
                    attempts=attempts,
                    status="quota",
                    error=str(exc),
                )
                raise
            except ReasoningError as exc:
                self._record(
                    key=key,
                    task=task,
                    model=model,
                    chars=chars_total,
                    usage=total,
                    duration=time.perf_counter() - started,
                    cache_hit=False,
                    attempts=attempts,
                    status="error",
                    error=str(exc),
                )
                raise
            total = _sum_usage(total, response.usage)
            if response.data is None:
                last_errors = ["the answer was not a JSON object"]
            else:
                try:
                    value = response_model.model_validate(response.data)
                    last_errors = validate(value) if validate else []
                except ValidationError as exc:
                    last_errors = _format_validation(exc)
                if not last_errors:
                    if self.cfg.cache:
                        self.db.cache_put(
                            key,
                            self.backend_name,
                            response.model or model,
                            task,
                            response.data,
                            total.model_dump(),
                        )
                    self._record(
                        key=key,
                        task=task,
                        model=response.model or model,
                        chars=chars_total,
                        usage=total,
                        duration=time.perf_counter() - started,
                        cache_hit=False,
                        attempts=attempts,
                        status="ok",
                    )
                    return CallResult(value, key, False, total, attempts, response.model or model)
            log.warning("%s: invalid answer (attempt %d): %s", task, attempts, last_errors[:3])
            previous = (response.text or "")[:4000]
            current_prompt = (
                f"{prompt}\n\n### Correction required\nYour previous answer was rejected by the "
                f"validator:\n" + "\n".join(f"- {e}" for e in last_errors) + "\nPrevious answer "
                f"(truncated):\n{previous}\n\nReturn a corrected, complete JSON object only."
            )
        self._record(
            key=key,
            task=task,
            model=model,
            chars=chars_total,
            usage=total,
            duration=time.perf_counter() - started,
            cache_hit=False,
            attempts=attempts,
            status="invalid",
            error="; ".join(last_errors)[:1000],
        )
        raise ReasoningValidationError(
            f"{task}: no valid answer after {attempts} attempts: {last_errors[:5]}"
        )

    def _complete_with_retry(self, request: ReasoningRequest) -> Any:
        assert self._backend is not None
        self.workdir.mkdir(parents=True, exist_ok=True)
        for delay in (*TRANSIENT_DELAYS_S, None):
            try:
                return self._backend.complete(request, self.workdir)
            except TransientBackendError as exc:
                if delay is None:
                    raise
                log.warning(
                    "%s: transient backend error, retrying in %.0fs: %s", request.task, delay, exc
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    # ------------------------------------------------------------ parallel helper

    def map[ItemT, R](self, fn: Callable[[ItemT], R], items: Sequence[ItemT]) -> list[R]:
        """Apply ``fn`` with at most ``max_parallel`` concurrent calls, preserving order.
        The first exception (e.g. quota/budget) cancels pending work and is re-raised."""
        if not items:
            return []
        workers = max(1, min(self.cfg.max_parallel, len(items)))
        if workers == 1:
            return [fn(item) for item in items]
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="reason") as pool:
            futures = [pool.submit(fn, item) for item in items]
            done, pending = wait(futures, return_when=FIRST_EXCEPTION)
            for fut in done:
                exc = fut.exception()
                if exc is not None:
                    for p in pending:
                        p.cancel()
                    raise exc
            return [f.result() for f in futures]
