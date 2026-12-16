"""
src/streaming/llm_forwarder.py
==============================
The one place that sends emotion payloads to the LLM module (LLM_ENDPOINT_URL).

Why this exists
---------------
Before this module only /analyze/text pushed its payload to the LLM. Voice,
video and live-call turns built the same payload and then never sent it, so the
LLM side only ever heard about typed text. There were also two separate POST
helpers (routers/text.py and routers/mock.py) with their own timeouts and error
handling.

Now every mode goes through process_and_print_unified_json(), which calls
forward() once at the end. routers/mock.py uses deliver() directly because it
wants the receiver's answer back.

How it works
------------
    process_and_print_unified_json()
          │  forward(payload)            (returns at once, never raises)
          ▼
    bounded queue  ──►  one background thread  ──►  deliver()  ──►  LLM_ENDPOINT_URL
                                                     (timeout, auth, retry)

* forward() snapshots the payload as JSON bytes and puts it on a queue. The
  caller's request never waits for the network.
* A single daemon thread drains the queue. It is created once and kept for the
  life of the process, so nothing can be garbage-collected mid-send (the old
  asyncio.create_task() result was not stored anywhere).
* deliver() does the HTTP POST with a timeout, an optional Bearer token, and a
  few retries with exponential back-off for network errors, 429 and 5xx.
* If the receiver is down long enough for the queue to fill, new payloads are
  dropped and logged rather than using unbounded memory.
"""

import json
import queue
import threading
import time

import httpx

from src.core.config import (
    LLM_ENDPOINT_URL,
    LLM_ENDPOINT_TOKEN,
    LLM_FORWARD_TIMEOUT_SECONDS,
    LLM_FORWARD_RETRIES,
    LLM_FORWARD_QUEUE_SIZE,
)

# The value .env.example used to ship with. Treated the same as "not set".
_PLACEHOLDER_URL = "http://placeholder.url/endpoint"

# Seconds before the first retry; doubles on each further retry (0.5, 1, 2 ...).
_BACKOFF_BASE_SECONDS = 0.5

_LOG = "[LLMForwarder]"


# ── Configuration helpers ─────────────────────────────────────────────────────

def endpoint_url() -> str:
    """The receiver URL, or "" when forwarding is switched off."""
    url = (LLM_ENDPOINT_URL or "").strip()
    if not url or url == _PLACEHOLDER_URL:
        return ""
    return url


def is_configured() -> bool:
    return bool(endpoint_url())


def _headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if LLM_ENDPOINT_TOKEN:
        headers["Authorization"] = f"Bearer {LLM_ENDPOINT_TOKEN}"
    return headers


def _make_client(timeout: float) -> httpx.Client:
    """Separate function so tests can swap in an httpx.MockTransport."""
    return httpx.Client(timeout=timeout)


def _is_retryable_status(status: int) -> bool:
    return status == 429 or status >= 500


# ── Synchronous delivery (used by the worker thread and by /mock/emit) ───────

def deliver(payload, timeout: float | None = None,
            retries: int | None = None) -> httpx.Response:
    """
    POSTs one payload to the LLM endpoint and returns the final response.

    payload  a dict, or JSON bytes already produced by forward().
    timeout  seconds per attempt (default LLM_FORWARD_TIMEOUT_SECONDS).
    retries  extra attempts after the first (default LLM_FORWARD_RETRIES).

    Returns the last response, even if it is an error status, so the caller can
    decide what to do with it. Raises the last httpx exception if every attempt
    failed at the network level. Raises RuntimeError if no endpoint is set.
    """
    url = endpoint_url()
    if not url:
        raise RuntimeError("LLM_ENDPOINT_URL is not configured.")

    timeout = LLM_FORWARD_TIMEOUT_SECONDS if timeout is None else timeout
    retries = LLM_FORWARD_RETRIES if retries is None else retries
    retries = max(0, retries)

    body = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode("utf-8")

    last_error: Exception | None = None
    response: httpx.Response | None = None

    with _make_client(timeout) as client:
        for attempt in range(retries + 1):
            if attempt > 0:
                time.sleep(_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
            try:
                response = client.post(url, content=body, headers=_headers())
                last_error = None
            except httpx.HTTPError as exc:   # timeouts, refused connections, DNS
                last_error = exc
                response = None
                continue

            if not _is_retryable_status(response.status_code):
                return response

    if response is not None:
        return response
    raise last_error  # type: ignore[misc]


# ── Fire-and-forget background forwarding ────────────────────────────────────

_queue: "queue.Queue[tuple[bytes, str]]" = queue.Queue(maxsize=max(1, LLM_FORWARD_QUEUE_SIZE))
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()


def _send_one(body: bytes, label: str) -> None:
    try:
        response = deliver(body)
        if response.is_success:
            print(f"{_LOG} ✅ {label} delivered — status {response.status_code}")
        else:
            print(f"{_LOG} ⚠️  {label} rejected — status {response.status_code}")
    except httpx.TimeoutException:
        print(f"{_LOG} ⚠️  {label} timed out after all attempts — dropped.")
    except Exception as exc:
        # The exception text is safe to log: it names the host, never the payload.
        print(f"{_LOG} ⚠️  {label} failed: {type(exc).__name__}: {exc} — dropped.")


def _worker_loop() -> None:
    while True:
        body, label = _queue.get()
        try:
            _send_one(body, label)
        finally:
            _queue.task_done()


def _ensure_worker() -> None:
    global _worker
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(
                target=_worker_loop, daemon=True, name="llm-forwarder"
            )
            _worker.start()


def forward(payload: dict) -> bool:
    """
    Queues a payload for delivery and returns immediately.

    Safe to call from any thread, with or without a running event loop. Never
    raises: a forwarding problem must not fail the user's request.

    Returns True if the payload was queued, False if forwarding is off, the
    payload could not be serialised, or the queue is full.
    """
    if not is_configured():
        return False

    try:
        # Snapshot now, so later changes to the dict cannot change what is sent.
        body = json.dumps(payload).encode("utf-8")
    except (TypeError, ValueError) as exc:
        print(f"{_LOG} ⚠️  payload is not JSON-serialisable, not sent: {exc}")
        return False

    label = f"request={payload.get('request_id', '?')}" if isinstance(payload, dict) else "payload"

    try:
        _queue.put_nowait((body, label))
    except queue.Full:
        print(f"{_LOG} ⚠️  queue full ({_queue.maxsize}) — {label} dropped.")
        return False

    _ensure_worker()
    return True


def wait_until_idle(timeout: float = 10.0) -> bool:
    """
    Blocks until every queued payload has been handled, or timeout passes.
    Meant for tests and for a clean shutdown. Returns True if the queue drained.
    """
    deadline = time.monotonic() + timeout
    while _queue.unfinished_tasks:
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True
