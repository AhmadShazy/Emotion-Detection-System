"""
tests/test_llm_forwarder.py
===========================
Tests for src/streaming/llm_forwarder.py, the single path that pushes emotion
payloads to the LLM module.

No real network is used. httpx.MockTransport stands in for the receiver, so
these run in well under a second and need no models.

What is covered:
  * every mode reaches the forwarder (voice-only, face-only and text payloads
    all go through process_and_print_unified_json)
  * the forwarded body is byte-for-byte the payload the API returns
  * Authorization header is sent only when a token is configured
  * retry on network error / 5xx / 429, no retry on other 4xx
  * forwarding is skipped when no URL is set, and never raises
  * a full queue drops instead of blocking
"""

import json
import os
import queue
import sys

import httpx
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.streaming import llm_forwarder
from src.streaming import unified_pipeline


URL = "http://llm.test/receive"


# ── Helpers ───────────────────────────────────────────────────────────────────

class Receiver:
    """A fake LLM endpoint. `answers` is the status (or exception) per attempt."""

    def __init__(self, answers=None):
        self.answers = list(answers or [200])
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.pop(0) if self.answers else 200
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, text="ok")


@pytest.fixture
def receiver(monkeypatch):
    fake = Receiver()
    monkeypatch.setattr(llm_forwarder, "LLM_ENDPOINT_URL", URL)
    monkeypatch.setattr(llm_forwarder, "LLM_ENDPOINT_TOKEN", "")
    monkeypatch.setattr(llm_forwarder, "_BACKOFF_BASE_SECONDS", 0.0)
    monkeypatch.setattr(
        llm_forwarder, "_make_client",
        lambda timeout: httpx.Client(transport=httpx.MockTransport(fake.handler),
                                     timeout=timeout),
    )
    yield fake
    llm_forwarder.wait_until_idle(5)


def voice_state(emotion="angry", confidence=0.8):
    return {"source": "voice", "emotion": emotion, "confidence": confidence,
            "average_emotion": emotion, "peak_emotion": emotion,
            "reliability": 0.9}


def face_state(emotion="Happy", confidence=0.7):
    return {"source": "face", "emotion": emotion, "confidence": confidence,
            "reliability": 0.9, "instability": 0.1}


def text_state(emotion="joy", confidence=0.9):
    return {"emotion": emotion, "confidence": confidence, "reliability": 1.0}


# ── Every mode is forwarded ──────────────────────────────────────────────────

@pytest.mark.parametrize("mode,states", [
    ("text",  dict(text_state=text_state(), voice_state=None, face_state=None)),
    ("voice", dict(text_state=None, voice_state=voice_state(), face_state=None)),
    ("video", dict(text_state=None, voice_state=voice_state(), face_state=face_state())),
    ("face",  dict(text_state=None, voice_state=None, face_state=face_state())),
])
def test_every_mode_is_forwarded_with_identical_body(receiver, mode, states):
    payload = unified_pipeline.process_and_print_unified_json(
        raw_text="hello there",
        voice_emo_raw="angry",
        face_emo_raw="happy",
        session_id=f"fwd-test-{mode}",
        request_id=f"turn-fwd-{mode}",
        **states,
    )
    assert llm_forwarder.wait_until_idle(5)

    assert len(receiver.requests) == 1, f"{mode} payload was not forwarded"
    sent = receiver.requests[0]
    assert str(sent.url) == URL
    assert sent.method == "POST"
    assert sent.headers["content-type"] == "application/json"
    assert json.loads(sent.content) == payload


def test_pipeline_forwards_before_websocket_push(receiver):
    """Live calls use on_payload; the forward must still happen for them."""
    pushed = []
    payload = unified_pipeline.process_and_print_unified_json(
        text_state=None, voice_state=voice_state(), face_state=face_state(),
        raw_text="", voice_emo_raw="angry", face_emo_raw="happy",
        session_id="fwd-test-live", request_id="turn-fwd-live",
        on_payload=pushed.append,
    )
    assert llm_forwarder.wait_until_idle(5)
    assert pushed == [payload]
    assert len(receiver.requests) == 1


# ── Headers ───────────────────────────────────────────────────────────────────

def test_no_authorization_header_without_token(receiver):
    llm_forwarder.deliver({"a": 1})
    assert "authorization" not in receiver.requests[0].headers


def test_bearer_token_is_sent_when_configured(receiver, monkeypatch):
    monkeypatch.setattr(llm_forwarder, "LLM_ENDPOINT_TOKEN", "secret-123")
    llm_forwarder.deliver({"a": 1})
    assert receiver.requests[0].headers["authorization"] == "Bearer secret-123"


# ── Retry policy ──────────────────────────────────────────────────────────────

def test_retries_server_errors_then_succeeds(receiver):
    receiver.answers = [503, 500, 200]
    response = llm_forwarder.deliver({"a": 1}, retries=2)
    assert response.status_code == 200
    assert len(receiver.requests) == 3


def test_retries_429(receiver):
    receiver.answers = [429, 200]
    assert llm_forwarder.deliver({"a": 1}, retries=2).status_code == 200
    assert len(receiver.requests) == 2


def test_retries_network_errors_then_succeeds(receiver):
    receiver.answers = [httpx.ConnectError("refused"), 200]
    assert llm_forwarder.deliver({"a": 1}, retries=1).status_code == 200
    assert len(receiver.requests) == 2


def test_does_not_retry_client_errors(receiver):
    receiver.answers = [422, 200]
    assert llm_forwarder.deliver({"a": 1}, retries=3).status_code == 422
    assert len(receiver.requests) == 1


def test_gives_up_after_retries_and_returns_last_response(receiver):
    receiver.answers = [500, 500, 500, 500]
    assert llm_forwarder.deliver({"a": 1}, retries=2).status_code == 500
    assert len(receiver.requests) == 3


def test_raises_last_network_error_when_every_attempt_fails(receiver):
    receiver.answers = [httpx.ConnectError("down")] * 3
    with pytest.raises(httpx.ConnectError):
        llm_forwarder.deliver({"a": 1}, retries=2)
    assert len(receiver.requests) == 3


def test_background_failure_never_raises(receiver):
    receiver.answers = [httpx.ReadTimeout("slow")] * 10
    assert llm_forwarder.forward({"request_id": "turn-x"}) is True
    assert llm_forwarder.wait_until_idle(5)


# ── Switched off / overloaded ────────────────────────────────────────────────

@pytest.mark.parametrize("url", ["", "   ", "http://placeholder.url/endpoint"])
def test_forward_is_skipped_when_not_configured(monkeypatch, url):
    monkeypatch.setattr(llm_forwarder, "LLM_ENDPOINT_URL", url)
    assert llm_forwarder.is_configured() is False
    assert llm_forwarder.forward({"request_id": "turn-x"}) is False
    with pytest.raises(RuntimeError):
        llm_forwarder.deliver({"a": 1})


def test_unserialisable_payload_is_not_sent(receiver):
    assert llm_forwarder.forward({"bad": object()}) is False
    assert receiver.requests == []


def test_full_queue_drops_instead_of_blocking(receiver, monkeypatch):
    tiny = queue.Queue(maxsize=1)
    tiny.put((b"{}", "already-waiting"))        # fill it, with no worker reading
    monkeypatch.setattr(llm_forwarder, "_queue", tiny)
    assert llm_forwarder.forward({"request_id": "turn-x"}) is False
    tiny.get_nowait()
    tiny.task_done()
