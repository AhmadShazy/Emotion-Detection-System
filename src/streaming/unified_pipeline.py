"""
src/streaming/unified_pipeline.py
==================================
Central emotion pipeline with thread-safe per-session state.

Conversation history removed — context window is managed by LLM side.
Sessions are kept for:
  - Per-user isolated EmotionStateManager (emotion smoothing)
  - Per-user isolated LLMAdapter
  - Thread safety across concurrent requests
"""

import json
import re
import uuid
import datetime
import threading
import time

from src.core import config
from src.core.config import LOG_PAYLOADS, PAYLOAD_UTC_OFFSET_MINUTES, MAX_SESSIONS
from src.core.emotion_labels import UNAVAILABLE, NO_READING, is_available
from src.streaming.emotion_state_manager import EmotionStateManager
from src.streaming.llm_adapter import LLMAdapter
from src.streaming import llm_forwarder

# ── Session configuration ─────────────────────────────────────────────────────
SESSION_TIMEOUT_MINUTES = 30

# Allowed shape of a caller-chosen session id: 1-128 characters of letters,
# digits, "-" and "_". Server-made ids (sess- + 8 hex) always match.
_SESSION_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")


class InvalidSessionId(ValueError):
    """The caller sent a session_id that is not a safe, short identifier."""


def validate_session_id(session_id: str | None) -> None:
    """
    Raises InvalidSessionId when a caller-supplied id has the wrong shape.

    None is fine (the server makes a new id). Anything else must match
    _SESSION_ID_PATTERN, so ids cannot be huge, contain spaces, slashes,
    control characters or markup, and cannot be used to flood logs.
    """
    if session_id is None:
        return
    if not isinstance(session_id, str) or not _SESSION_ID_PATTERN.fullmatch(session_id):
        raise InvalidSessionId(
            "session_id must be 1-128 characters: letters, digits, '-' or '_'."
        )


# ── Session store ─────────────────────────────────────────────────────────────
_sessions: dict   = {}
_sessions_lock    = threading.Lock()


# ── Session object ────────────────────────────────────────────────────────────

class _Session:
    """
    Holds per-user isolated state.
    Conversation history removed — LLM handles context on its side.
    """
    def __init__(self, session_id: str):
        self.session_id  = session_id
        self.created_at  = time.time()
        self.last_active = time.time()
        self.state_manager = EmotionStateManager()
        self.llm_adapter   = LLMAdapter()
        self.lock          = threading.Lock()

    def touch(self):
        self.last_active = time.time()

    def is_expired(self):
        idle_seconds = time.time() - self.last_active
        return idle_seconds > SESSION_TIMEOUT_MINUTES * 60


# ── Session manager helpers ───────────────────────────────────────────────────

def _evict_idlest_locked() -> None:
    """
    Drops the session idle the longest. Caller must hold _sessions_lock.

    Runs only when MAX_SESSIONS is reached, so memory stays bounded however
    many ids callers invent. The dropped caller simply starts fresh next turn,
    exactly as after the 30-minute expiry.
    """
    idlest = min(_sessions.values(), key=lambda s: s.last_active)
    del _sessions[idlest.session_id]
    print(f"[Session] Limit of {MAX_SESSIONS} reached, "
          f"dropped idlest session: {idlest.session_id}")


def get_or_create_session(session_id: str | None = None) -> _Session:
    validate_session_id(session_id)
    with _sessions_lock:
        if session_id is None or session_id not in _sessions:
            new_id  = session_id or f"sess-{uuid.uuid4().hex[:8]}"
            while len(_sessions) >= max(1, MAX_SESSIONS):
                _evict_idlest_locked()
            session = _Session(new_id)
            _sessions[new_id] = session
            return session

        session = _sessions[session_id]
        session.touch()
        return session


def close_session(session_id: str) -> bool:
    with _sessions_lock:
        return _sessions.pop(session_id, None) is not None


def active_session_count() -> int:
    with _sessions_lock:
        return len(_sessions)


# ── Background expiry thread ──────────────────────────────────────────────────

def _expiry_worker():
    while True:
        time.sleep(5 * 60)
        with _sessions_lock:
            expired = [sid for sid, s in _sessions.items() if s.is_expired()]
            for sid in expired:
                del _sessions[sid]
                print(f"[Session] ⏱  Expired session removed: {sid}")


_expiry_thread = threading.Thread(
    target=_expiry_worker, daemon=True, name="session-expiry"
)
_expiry_thread.start()


# ── Payload identifiers ───────────────────────────────────────────────────────

_PAYLOAD_TZ = datetime.timezone(datetime.timedelta(minutes=PAYLOAD_UTC_OFFSET_MINUTES))


def payload_timestamp(now: datetime.datetime | None = None) -> str:
    """ISO-8601 with an explicit offset, e.g. 2026-12-11T12:10:00+05:00."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return now.astimezone(_PAYLOAD_TZ).isoformat(timespec="seconds")


def resolve_request_id(request_id: str | None) -> str:
    """Echo the caller's request_id when it sent one, otherwise make one up."""
    if request_id is not None and str(request_id).strip():
        return str(request_id).strip()
    return f"turn-{uuid.uuid4().hex[:12]}"


# ── Modality state builders ───────────────────────────────────────────────────

def build_voice_state(emotion: str, confidence: float, embedding=None,
                      probabilities: dict | None = None) -> dict | None:
    """
    Builds the voice modality dict the fusion engine consumes.

    Shared by every path that runs speech emotion recognition (the upload
    paths and the live call), so the same audio cannot score differently
    depending on which mode it arrived through.

    `probabilities` is SpeechBrain's full softmax over its four labels
    ({"Happy": .., "Angry": .., "Neutral": .., "Sad": ..}). Fusion soft-votes
    with the whole vector; without it, fusion falls back to the top label.

    Reliability is signal quality, NOT confidence. It used to be "confidence
    plus 0.15, capped at 1". Fusion weights each modality by reliability and
    then multiplies by confidence again, so voice entered fusion at roughly
    confidence squared: a 0.6 SpeechBrain reading counted as 0.45 of its
    weight, and text routinely outvoted voice despite voice's larger 0.4 base
    weight. The confidence now enters fusion once, through the probabilities.
    Speech has already passed the silence gate before this is called, so the
    signal is treated as usable (1.0).
    """
    if not emotion or emotion == NO_READING:
        return None

    state = {
        "source":          "voice",
        "emotion":         emotion,
        "confidence":      round(confidence, 4),
        "average_emotion": emotion,
        "peak_emotion":    emotion,
        "reliability":     1.0,
    }
    if probabilities:
        state["probabilities"] = {label: round(float(score), 4)
                                  for label, score in probabilities.items()}

    # The voice head's raw scores feed the learned voice+face fusion. With
    # VOICE_CLASSES=blend or graft (src/core/config.py) its scores are also
    # combined with SpeechBrain's into one six-class voice reading, so a
    # frightened or disgusted voice is no longer forced into happy, angry,
    # neutral or sad (flaw #7, src/core/voice_classes.py). With the default
    # "speechbrain" the label stays on SpeechBrain's IEMOCAP output: the voice
    # head on its own failed the sadness check on the CREMA-D locked test.
    if embedding is not None:
        from src.core import crema_heads
        if crema_heads.enabled():
            try:
                head = crema_heads.predict_voice(embedding)
                state["head_raw_probabilities"] = head["raw_probabilities"]
            except Exception as exc:
                print(f"[VoicePipeline] Voice head failed; AV fusion will use the rules: {exc}")
            else:
                _apply_voice_classes(state, probabilities, head["probabilities"])
    return state


def _apply_voice_classes(state: dict, speechbrain: dict | None, head: dict) -> None:
    """Replaces the four-class voice reading with the configured six-class one."""
    from src.core import config
    from src.core.voice_classes import combine
    merged = combine(speechbrain, head, config.VOICE_CLASSES, config.VOICE_CLASS_WEIGHT)
    if not merged:
        return
    label = max(merged, key=merged.get)
    state["emotion"]         = label
    state["average_emotion"] = label
    state["peak_emotion"]    = label
    state["confidence"]      = round(merged[label], 4)
    state["probabilities"]   = {k: round(v, 4) for k, v in merged.items()}


def build_text_state(text: str, te_results: list) -> dict | None:
    """
    Builds the text modality dict from RoBERTa go_emotions results.

    te_results is the list analyze_text_emotion() returns, highest score
    first. Every label in it is kept under "probabilities" so fusion can add
    related labels together (remorse + sadness + disappointment all count
    toward sad) instead of using the top label alone.
    """
    if not text or not text.strip() or text == NO_READING or not te_results:
        return None

    top = te_results[0]
    # Signal quality, not confidence (see build_voice_state). The numbers are
    # TEXT_SHORT_WORDS / TEXT_SHORT_RELIABILITY / TEXT_PUNCTUATION_BONUS in
    # src/core/config.py (defaults 3 words / 0.7 / +0.2).
    reliability = (config.TEXT_SHORT_RELIABILITY
                   if len(text.split()) < config.TEXT_SHORT_WORDS else 1.0)
    if "!" in text or "?" in text:
        reliability = min(1.0, reliability + config.TEXT_PUNCTUATION_BONUS)
    return {"emotion": top["label"], "confidence": top["score"],
            "reliability": reliability,
            "probabilities": {r["label"]: r["score"] for r in te_results}}


def raw_modality_label(state: dict | None, raw_label: str | None) -> str:
    """
    The raw label a modality reports to the tone rules, or "unavailable".

    A modality that did not run, failed, or gave no usable reading is
    "unavailable", never "neutral". Before v1.6 every route passed "neutral"
    for a missing voice or face, so the tone rules treated a typed message as
    if it had been spoken in a level voice and text mode could never produce
    tones like hostile or somber. The test for "usable" is the same one fusion
    applies, so tone and fusion always agree on which modalities exist.
    """
    if EmotionStateManager.usable(state) is None:
        return UNAVAILABLE
    if is_available(raw_label):
        return str(raw_label)
    return str(state["emotion"])


# ── Core pipeline function ────────────────────────────────────────────────────

def process_and_print_unified_json(
    text_state,
    voice_state,
    face_state,
    raw_text:      str,
    voice_emo_raw: str | None = UNAVAILABLE,
    face_emo_raw:  str | None = UNAVAILABLE,
    session_id:    str | None = None,
    on_payload=None,
    request_id:    str | None = None,
) -> dict:
    """
    Routes emotion states through the per-session pipeline and returns
    the final V2 JSON payload.

    Conversation history is NOT stored here.
    Context window management is handled by the LLM side.
    """
    # ── 1. Get or create isolated session ─────────────────────────────────────
    session = get_or_create_session(session_id)

    with session.lock:

        # ── 2. Fusion ─────────────────────────────────────────────────────────
        unified_emotion_data = session.state_manager.fuse(
            text_state, voice_state, face_state
        )

        # Opt-in (DIAG_LOG=true): what each modality said, for accuracy work.
        from src.core import diagnostics
        diagnostics.log_turn(raw_text, text_state, voice_state, face_state,
                             unified_emotion_data)

        # ── 3. Build raw inputs ───────────────────────────────────────────────
        # A missing modality is "unavailable", not "neutral" (see
        # raw_modality_label), whatever the caller passed in.
        raw_inputs = {
            "text":          raw_text,
            "timestamp":     payload_timestamp(),
            # The voice state's own label wins over the caller's raw SER
            # label: with six voice classes (flaw #7) the two can differ, and
            # tone must describe the reading fusion used.
            "voice_emotion": raw_modality_label(
                voice_state,
                voice_state.get("emotion") if voice_state else voice_emo_raw),
            "face_emotion":  raw_modality_label(face_state, face_emo_raw),
        }

        context = {
            "session_id": session.session_id,
            "request_id": resolve_request_id(request_id),
        }

        # ── 4. LLM adapter ────────────────────────────────────────────────────
        payload = session.llm_adapter.process(
            fusion_output=unified_emotion_data,
            raw_inputs=raw_inputs,
            context=context,
        )

    # ── 5. Server-side log ────────────────────────────────────────────────────
    # One line by default. The full payload contains the user's transcribed
    # speech, so dumping it on every request writes what people said into the
    # server log — fine on a laptop, wrong for a hosted service. Set
    # LOG_PAYLOADS=true to get the full dump back while developing.
    emotion = payload["emotion_analysis"]
    conflict = payload.get("conflict_analysis", {})
    print(
        f"[Payload] session={payload['session_id']} "
        f"request={payload['request_id']} "
        f"emotion={emotion['dominant_emotion']} "
        f"conf={emotion['confidence']} "
        f"tone={payload['tone_analysis']['tone']}"
        + (f" conflict={conflict['type']}" if conflict.get("detected") else "")
    )

    if LOG_PAYLOADS:
        print(json.dumps(payload, indent=2))

    # ── 6. Forward to the LLM module ──────────────────────────────────────────
    # Every mode (text, voice, video, live call) reaches this line, so this one
    # call is how all of them push to LLM_ENDPOINT_URL. It only queues the
    # payload; a background thread does the HTTP POST, so a slow or broken
    # receiver never delays or fails this request.
    llm_forwarder.forward(payload)

    # ── 7. Optional WebSocket push ────────────────────────────────────────────
    if on_payload is not None:
        on_payload(payload)

    return payload
