"""Explain native code refused by Windows Smart App Control instead of a raw traceback.

Smart App Control asks Microsoft's cloud service whether unsigned native code (most Python
wheels) is safe and blocks it when the service cannot decide. Verdicts are per release and
change over time: the newest releases of less common packages are often refused, and a module
that loaded yesterday can be refused today, sometimes only for a few minutes. Standard library
only: this must work when the refused module is pydantic's own core.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, packages_distributions, version
from pathlib import PureWindowsPath

BLOCK_MESSAGE = "Application Control policy has blocked"
WINERROR_BLOCKED = 4551  # ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION (ctypes loads)


@dataclass(frozen=True)
class Refusal:
    """A native file Windows refused to load and the installed release shipping it."""

    file: str
    release: tuple[str, str] | None  # (distribution, installed version)


def find_refusal(exc: BaseException | None, package: str | None = None) -> Refusal | None:
    """The Smart App Control refusal in ``exc`` or its cause/context chain (stage errors wrap
    the original error), if any. ``package`` names the top-level module being loaded for
    errors that do not say which file was refused (ctypes raises OSError without a filename;
    a failed import only knows the extension's short name, e.g. ``_internal``)."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ImportError | OSError) and (
            BLOCK_MESSAGE in str(exc) or getattr(exc, "winerror", None) == WINERROR_BLOCKED
        ):
            path = exc.path if isinstance(exc, ImportError) else exc.filename
            top = _top_level(str(path) if path else None) or package
            file = str(path) if path else f"a native library of {package}" if package else str(exc)
            return Refusal(file, _release(top))
        exc = exc.__cause__ or exc.__context__
    return None


def refusal_note(exc: BaseException, package: str) -> str:
    """Suffix for warnings about features that degrade when ``package`` cannot load."""
    if find_refusal(exc, package) is None:
        return ""
    return " (refused by Windows Smart App Control; run `python -m clipper doctor`)"


def explain(refusals: Sequence[Refusal]) -> str:
    lines = ["Windows Smart App Control refused to load:"]
    for r in refusals:
        lines.append(f"  {r.file}" + (f" ({r.release[0]} {r.release[1]})" if r.release else ""))
    first = next((r.release for r in refusals if r.release), None)
    example = f' (for example "{first[0]}<{first[1]}")' if first else ""
    lines += [
        "Its verdicts change over time and some refusals lift within minutes: retry first.",
        "If it persists, Windows does not trust that release: constrain the package to an older",
        f"release in pyproject.toml{example}, then run `uv lock` and your `uv sync` command",
        'again. README: "Windows Smart App Control".',
    ]
    return "\n".join(lines)


def _top_level(path: str | None) -> str | None:
    """Top-level package of a file inside site-packages."""
    parts = PureWindowsPath(path or "").parts
    lowered = [p.lower() for p in parts]
    if "site-packages" not in lowered:
        return None
    i = len(lowered) - 1 - lowered[::-1].index("site-packages")
    return parts[i + 1].removesuffix(".libs") if i + 1 < len(parts) else None


def _release(top: str | None) -> tuple[str, str] | None:
    for dist in packages_distributions().get(top or "", []):
        try:
            return re.sub(r"[-_.]+", "-", dist).lower(), version(dist)
        except PackageNotFoundError:
            continue
    return None
