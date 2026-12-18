"""
tests/test_sessions_hardening.py
================================
FYP 2 Phase 4, flaw #14 (sessions) and the last part of flaw #15 (text model
down must not look like a real neutral reading).

Shazy's choice: callers may keep choosing their own session_id, but the id
must have a safe shape, and the number of sessions in memory is capped.

No models are loaded here.

Run:  python -m pytest tests/test_sessions_hardening.py -v
"""

import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.streaming import unified_pipeline as up
import routers.text as text_router


@pytest.fixture
def clean_sessions(monkeypatch):
    """An empty session store for each test, restored afterwards."""
    monkeypatch.setattr(up, "_sessions", {})
    yield up._sessions


# ── Session id shape ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("good", [
    None,
    "sess-a1b2c3d4",                       # what the server makes
    "sess-mock-conflict_masked_anger",     # contract example ids
    "user_42",
    "a" * 128,
])
def test_valid_session_ids_are_accepted(good):
    up.validate_session_id(good)


@pytest.mark.parametrize("bad", [
    "",
    "a" * 129,
    "has space",
    "../../etc/passwd",
    "<script>",
    "new\nline",
    "sess-ü",
])
def test_malformed_session_ids_are_rejected(bad):
    with pytest.raises(up.InvalidSessionId):
        up.validate_session_id(bad)


def test_caller_ids_still_work_and_continue(clean_sessions):
    """Option A: a caller-chosen id is kept and reused, as before."""
    first = up.get_or_create_session("caller-made-id")
    again = up.get_or_create_session("caller-made-id")
    assert first is again
    assert first.session_id == "caller-made-id"


def test_server_ids_unchanged(clean_sessions):
    session = up.get_or_create_session(None)
    assert session.session_id.startswith("sess-")
    assert len(session.session_id) == len("sess-") + 8


# ── Session cap ───────────────────────────────────────────────────────────────

def test_session_count_is_capped_and_idlest_dropped(clean_sessions, monkeypatch):
    monkeypatch.setattr(up, "MAX_SESSIONS", 3)

    a = up.get_or_create_session("a")
    b = up.get_or_create_session("b")
    c = up.get_or_create_session("c")
    # Make "b" the idlest, then touch "a" and "c".
    b.last_active -= 100
    a.last_active -= 10

    up.get_or_create_session("d")

    assert len(clean_sessions) == 3
    assert "b" not in clean_sessions
    assert set(clean_sessions) == {"a", "c", "d"}


def test_existing_session_does_not_evict(clean_sessions, monkeypatch):
    monkeypatch.setattr(up, "MAX_SESSIONS", 2)
    up.get_or_create_session("a")
    up.get_or_create_session("b")
    up.get_or_create_session("a")   # reuse, not a new one
    assert set(clean_sessions) == {"a", "b"}


# ── Routes ────────────────────────────────────────────────────────────────────

def _text_client():
    app = FastAPI()
    app.include_router(text_router.router, prefix="/analyze")
    return TestClient(app)


def test_text_route_rejects_malformed_session_id(monkeypatch):
    monkeypatch.setattr(text_router.registry, "is_available", lambda name: True)
    response = _text_client().post(
        "/analyze/text", json={"text": "hello", "session_id": "bad id!"},
    )
    assert response.status_code == 400
    assert "session_id" in response.json()["detail"]


def test_text_route_is_503_when_text_model_is_down(monkeypatch):
    """
    Flaw #15: with RoBERTa not loaded, text mode used to answer 200 with a
    neutral 0.0 reading and forward it. Now it is a 503 and nothing is built.
    """
    monkeypatch.setattr(text_router.registry, "is_available", lambda name: False)
    built = []
    monkeypatch.setattr(
        text_router, "process_and_print_unified_json",
        lambda **kwargs: built.append(kwargs),
    )
    response = _text_client().post("/analyze/text", json={"text": "I am fine"})
    assert response.status_code == 503
    assert built == []
