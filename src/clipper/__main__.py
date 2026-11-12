"""``python -m clipper``. Native code refused by Windows Smart App Control gets an explanation
instead of a traceback, at startup (pydantic's core) or inside a command."""

import sys

from clipper.smart_app_control import explain, find_refusal

try:
    from clipper.cli import app

    app()
except (ImportError, OSError) as exc:
    refusal = find_refusal(exc)
    if refusal is None:
        raise
    sys.exit(explain([refusal]))
