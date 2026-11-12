from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import pydantic_core
import pytest

from clipper.errors import StageError
from clipper.smart_app_control import explain, find_refusal

REFUSED = "An Application Control policy has blocked this file."


def refused_core_import() -> ImportError:
    """What CPython raises when Windows refuses an extension: short name + file path."""
    pyd = Path(pydantic_core.__file__).with_name("_pydantic_core.cp314-win_amd64.pyd")
    return ImportError(
        f"DLL load failed while importing _pydantic_core: {REFUSED}",
        name="_pydantic_core",
        path=str(pyd),
    )


def test_refusal_behind_a_stage_error_names_the_installed_release() -> None:
    cause = refused_core_import()
    with pytest.raises(StageError) as info:
        try:
            raise cause
        except ImportError as exc:
            raise StageError("diarize", f"ImportError: {exc}") from exc
    refusal = find_refusal(info.value)
    installed = version("pydantic-core")
    assert refusal is not None
    assert refusal.file == cause.path
    assert refusal.release == ("pydantic-core", installed)
    assert f'"pydantic-core<{installed}"' in explain([refusal])


def test_ctypes_refusal_without_a_filename_is_attributed_to_the_loading_package() -> None:
    refused_dll = OSError(0, REFUSED, None, 4551)  # what ctypes.CDLL raises
    refusal = find_refusal(refused_dll, "pydantic_core")
    assert refusal is not None
    assert refusal.release == ("pydantic-core", version("pydantic-core"))


def test_ordinary_failures_are_not_reported_as_refusals() -> None:
    assert find_refusal(ImportError("No module named 'pyannote'", name="pyannote")) is None
    assert find_refusal(OSError(2, "No such file or directory", "model.onnx")) is None
    assert find_refusal(StageError("diarize", "ValueError: no speech found")) is None
