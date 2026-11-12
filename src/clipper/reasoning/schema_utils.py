"""Pydantic model -> strict, self-contained JSON Schema for agent CLI structured output.

Codex (OpenAI structured outputs) requires: every object closed (``additionalProperties:
false``), every property listed in ``required``, no ``$ref`` surprises and a small keyword
subset. Claude Code accepts any valid JSON Schema. We emit the strict common subset and
enforce numeric ranges etc. ourselves with Pydantic after the call.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

_DROP_KEYS = {
    "default",
    "title",
    "examples",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "pattern",
    "format",
    "discriminator",
}


def _inline(node: Any, defs: dict[str, Any], depth: int = 0) -> Any:
    if depth > 40:
        raise ValueError("schema nesting too deep (recursive model?)")
    if isinstance(node, dict):
        if "$ref" in node:
            ref = node["$ref"].split("/")[-1]
            resolved = copy.deepcopy(defs[ref])
            extra = {k: v for k, v in node.items() if k != "$ref"}
            resolved.update(extra)
            return _inline(resolved, defs, depth + 1)
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _DROP_KEYS or key == "$defs":
                continue
            if key == "properties" and isinstance(value, dict):
                # keys here are field names (a field may be called "title"/"format"/...):
                # only their sub-schemas are cleaned
                out[key] = {name: _inline(sub, defs, depth + 1) for name, sub in value.items()}
            else:
                out[key] = _inline(value, defs, depth + 1)
        if out.get("type") == "object" or "properties" in out:
            out["type"] = "object"
            props = out.get("properties", {})
            out["properties"] = props
            out["required"] = list(props.keys())
            out["additionalProperties"] = False
        return out
    if isinstance(node, list):
        return [_inline(v, defs, depth + 1) for v in node]
    return node


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    raw = model.model_json_schema()
    defs = raw.get("$defs", {})
    schema = _inline(raw, defs)
    if not isinstance(schema, dict):
        raise ValueError("schema root must be an object")
    return schema
