"""YouTube's optional audience-replay signal; never inferred from editorial scores."""

from __future__ import annotations

import math
from typing import Any


def clean_heatmap(raw: Any) -> list[dict[str, float]]:
    if not isinstance(raw, list):
        return []
    bins = []
    for item in raw[:2000]:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item["start_time"])
            end = float(item["end_time"])
            value = float(item["value"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if all(math.isfinite(x) for x in (start, end, value)) and 0 <= start < end:
            bins.append({"start_time": start, "end_time": end, "value": min(1.0, max(0.0, value))})
    return sorted(bins, key=lambda b: b["start_time"])


def replay_interest(bins: list[dict[str, float]], start: float, end: float) -> float:
    """Time-weighted normalized replay intensity, not an absolute viewer count."""
    covered = weighted = 0.0
    for item in bins:
        overlap = max(0.0, min(end, item["end_time"]) - max(start, item["start_time"]))
        covered += overlap
        weighted += overlap * item["value"]
    return round(weighted / covered, 4) if covered else 0.0
