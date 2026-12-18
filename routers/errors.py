"""
routers/errors.py

One place that turns an unexpected server failure into a safe HTTP 500.

Why this exists (flaw #15, FYP 2 Phase 4):
    Every route used to answer a crash with
        HTTPException(500, detail=f"... pipeline error: {exc}")
    which sends the raw Python exception text to the browser. That text can
    hold server file paths, library versions and pieces of the user's input,
    and it means nothing to a user anyway.

What happens now:
    - The full exception and traceback are printed to the server log, tagged
      with a short reference id.
    - The client only gets a plain sentence plus that same reference id, so a
      failed request can still be matched to its log line when debugging.

Only error responses change. The emotion payload sent to the LLM side is
never built on this path, so its keys, nesting and types are untouched.
"""

import traceback
import uuid

from fastapi import HTTPException


def server_error(mode: str, exc: BaseException) -> HTTPException:
    """
    Logs an unexpected failure and returns a safe 500 to raise.

    mode is the user-facing name of the analysis, e.g. "Voice", "Video".

    Usage:
        except Exception as exc:
            raise server_error("Voice", exc) from exc
    """
    reference = uuid.uuid4().hex[:8]

    # Full detail stays on the server.
    print(f"[Error] {mode} analysis failed (ref {reference}): "
          f"{type(exc).__name__}: {exc}")
    traceback.print_exception(type(exc), exc, exc.__traceback__)

    # The client only sees a fixed sentence and the reference id.
    return HTTPException(
        status_code=500,
        detail=(
            f"{mode} analysis failed on the server. "
            f"Please try again. Reference: {reference}"
        ),
    )
