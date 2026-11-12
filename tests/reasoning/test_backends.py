"""Parsing of real agent-CLI outputs captured on 2026-11-11 (Claude Code 2.1.317, Codex 0.167)."""

from __future__ import annotations

import json
import typing

from pydantic import BaseModel

from clipper.editorial.llm_models import (
    DiscoveryAnswer,
    GlobalMapAnswer,
    GlobalSummaryAnswer,
    VerifyAnswer,
)
from clipper.errors import QuotaExceededError, ReasoningError
from clipper.reasoning.base import TransientBackendError, classify_failure, extract_json_object
from clipper.reasoning.claude_code import parse_envelope, usage_from_envelope
from clipper.reasoning.codex import parse_events
from clipper.reasoning.schema_utils import strict_json_schema

CLAUDE_ENVELOPE = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": '{"verdict":"reject","score":4,"reason":"..."}',
    "structured_output": {"verdict": "reject", "score": 4, "reason": "..."},
    "total_cost_usd": 0.0005697,
    "usage": {
        "input_tokens": 2,
        "cache_creation_input_tokens": 1250,
        "cache_read_input_tokens": 0,
        "output_tokens": 639,
        "output_tokens_details": {"thinking_tokens": 299},
    },
    "modelUsage": {"claude-haiku-5-5": {"inputTokens": 2, "outputTokens": 639}},
    "num_turns": 2,
}

CODEX_JSONL = "\n".join(
    [
        '{"type":"thread.started","thread_id":"01a1cadd-8c13-7511-a015-2a12948a46e0"}',
        '{"type":"turn.started"}',
        '{"type":"item.completed","item":{"id":"item_0","type":"agent_message",'
        '"text":"{\\"verdict\\":\\"approve\\",\\"score\\":8.5}"}}',
        '{"type":"turn.completed","usage":{"input_tokens":14207,"cached_input_tokens":0,'
        '"cache_write_input_tokens":0,"output_tokens":70,"reasoning_output_tokens":0}}',
    ]
)

CODEX_MODEL_ERROR = "\n".join(
    [
        '{"type":"thread.started","thread_id":"x"}',
        '{"type":"turn.started"}',
        '{"type":"error","message":"The \'gpt-6.1-sol\' model is not supported when using '
        'Codex with a ChatGPT account."}',
        '{"type":"turn.failed","error":{"message":"The \'gpt-6.1-sol\' model is not supported '
        'when using Codex with a ChatGPT account."}}',
    ]
)


def test_claude_envelope_yields_structured_output_and_full_input_tokens() -> None:
    env = parse_envelope("warning on first line\n" + json.dumps(CLAUDE_ENVELOPE))
    assert env["structured_output"]["verdict"] == "reject"
    usage, model = usage_from_envelope(env)
    assert usage.input_tokens == 2 + 1250 + 0
    assert usage.output_tokens == 639 and usage.reasoning_tokens == 299
    assert usage.cost_usd == 0.0005697 and model == "claude-haiku-5-5"


def test_codex_events_yield_message_and_usage() -> None:
    _, usage, errors, message = parse_events(CODEX_JSONL)
    assert errors == []
    assert json.loads(message) == {"verdict": "approve", "score": 8.5}
    assert usage.input_tokens == 14207 and usage.output_tokens == 70


def test_codex_errors_are_collected() -> None:
    _, _, errors, message = parse_events(CODEX_MODEL_ERROR)
    assert message == "" and len(errors) == 2
    assert "not supported" in errors[0]


def test_failure_classification() -> None:
    assert isinstance(
        classify_failure("Claude AI usage limit reached|1731400000"), QuotaExceededError
    )
    assert isinstance(
        classify_failure("You've hit your usage limit. Try again at 3pm"), QuotaExceededError
    )
    assert isinstance(classify_failure("API Error: 529 overloaded"), TransientBackendError)
    err = classify_failure("model not found")
    assert type(err) is ReasoningError


def test_json_extraction_from_prose_and_fences() -> None:
    assert extract_json_object('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_object('prefix {"a": {"b": "}"}} suffix') == {"a": {"b": "}"}}
    assert extract_json_object("no json here") is None


def _walk(node: object) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    if isinstance(node, dict):
        found.append(node)
        for v in node.values():
            found.extend(_walk(v))
    elif isinstance(node, list):
        for v in node:
            found.extend(_walk(v))
    return found


def test_strict_schema_is_closed_and_fully_required() -> None:
    for model in (VerifyAnswer, GlobalMapAnswer):
        schema = strict_json_schema(model)
        text = json.dumps(schema)
        assert "$ref" not in text and "$defs" not in text and '"default"' not in text
        for node in _walk(schema):
            if node.get("type") == "object":
                props = node["properties"]
                assert isinstance(props, dict)
                assert node["additionalProperties"] is False
                assert sorted(node["required"]) == sorted(props)


def _nested_models(annotation: object) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for arg in typing.get_args(annotation) for m in _nested_models(arg)]


def _assert_fields_match(model: type[BaseModel], node: dict[str, object]) -> None:
    if node.get("type") == "array":
        node = node["items"]  # type: ignore[assignment]
    if "anyOf" in node:
        node = next(n for n in node["anyOf"] if n.get("type") != "null")  # type: ignore[attr-defined,union-attr]
    props = node["properties"]
    assert isinstance(props, dict)
    assert set(props) == set(model.model_fields), model.__name__
    for name, field in model.model_fields.items():
        for sub in _nested_models(field.annotation):
            _assert_fields_match(sub, props[name])


def test_strict_schema_keeps_every_model_field_including_keyword_names() -> None:
    for model in (VerifyAnswer, GlobalMapAnswer, DiscoveryAnswer, GlobalSummaryAnswer):
        _assert_fields_match(model, strict_json_schema(model))
