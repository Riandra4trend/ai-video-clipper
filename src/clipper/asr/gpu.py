"""CUDA runtime discovery for CTranslate2 (faster-whisper).

On Windows the cuBLAS / cuDNN DLLs come from the ``nvidia-*-cu12`` wheels, which install them
under ``site-packages/nvidia/<lib>/bin``. Those directories are not on the DLL search path, so
CTranslate2 fails (or aborts the process) when it first needs cuBLAS/cuDNN. ``prepare_cuda``
registers them once per process.
"""

from __future__ import annotations

import contextlib
import logging
import os
import site
import sys
import threading
from pathlib import Path

log = logging.getLogger(__name__)

_lock = threading.Lock()
_prepared = False
_dll_handles: list[object] = []  # keep AddDllDirectory cookies alive for the process lifetime


def nvidia_bin_dirs() -> list[Path]:
    """Existing ``site-packages/nvidia/*/bin`` directories (deduplicated, sorted)."""
    roots: list[str] = []
    with contextlib.suppress(AttributeError):  # virtualenv builds without getsitepackages
        roots.extend(site.getsitepackages())
    roots.extend(p for p in sys.path if p.endswith("site-packages"))
    found: dict[str, Path] = {}
    for root in roots:
        nvidia = Path(root) / "nvidia"
        if not nvidia.is_dir():
            continue
        for lib in nvidia.iterdir():
            bin_dir = lib / "bin"
            if bin_dir.is_dir():
                found[str(bin_dir.resolve()).lower()] = bin_dir.resolve()
    return sorted(found.values())


def _register_dll_dirs() -> None:
    dirs = nvidia_bin_dirs()
    if not dirs:
        log.debug("no site-packages/nvidia/*/bin directories found")
        return
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    known = {p.lower() for p in path_entries}
    new_entries = [str(d) for d in dirs if str(d).lower() not in known]
    for d in dirs:
        add = getattr(os, "add_dll_directory", None)
        if add is not None:
            _dll_handles.append(add(str(d)))
    if new_entries:
        # CTranslate2 resolves cuDNN sub-libraries with LoadLibrary at run time, which consults
        # PATH rather than the AddDllDirectory list.
        os.environ["PATH"] = os.pathsep.join([*new_entries, *path_entries])
    log.debug("registered CUDA DLL directories: %s", ", ".join(map(str, dirs)))


def prepare_cuda() -> bool:
    """Make the pip-installed CUDA DLLs loadable (Windows) and report whether CTranslate2 sees
    a CUDA device. Safe to call repeatedly and on CPU-only machines."""
    global _prepared
    with _lock:
        if not _prepared:
            if sys.platform == "win32":
                _register_dll_dirs()
            _prepared = True
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception as exc:  # driver missing, DLL load failure, CPU-only build
        log.debug("CUDA unavailable for CTranslate2: %s", exc)
        return False
