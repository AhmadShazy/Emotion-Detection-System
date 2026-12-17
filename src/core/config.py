"""
src/core/config.py
==================
Central configuration loader.

Every setting the application reads comes from here. No other module should
touch os.environ directly, so there is exactly one place to look when behaviour
depends on the environment.

Values come from a .env file in the project root, or from real environment
variables when deployed (which is how hosting platforms inject secrets).
See .env.example for the full list.
"""

import os
from dotenv import load_dotenv

# Real environment variables win over .env, which is what you want in
# production: the platform's injected secrets should not be overridden by a
# stray file left in the image.
load_dotenv(override=False)


def _env(name: str, default: str = "") -> str:
    """
    Reads an environment variable, case-insensitively.

    Why case-insensitively: Windows environment variables are case-insensitive,
    so a .env typo like `API_KEYs=...` still resolves during local development.
    On Linux it does not — os.getenv("API_KEYS") simply returns nothing. For the
    auth settings that meant deploying to a Linux host could silently produce an
    empty key set and disable authentication, with no error anywhere. Matching
    case-insensitively makes both platforms behave identically.
    """
    value = os.getenv(name)
    if value is not None:
        return value

    target = name.lower()
    for key, val in os.environ.items():
        if key.lower() == target:
            return val

    return default


def _env_bool(name: str, default: bool = False) -> bool:
    return _env(name, str(default)).strip().lower() == "true"


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)).strip())
    except ValueError:
        print(f"[Config] {name} is not a whole number — using {default}.")
        return default


def _env_fraction(name: str, default: float) -> float:
    """
    Reads a number between 0.0 and 1.0. A value that is not a number, or is
    outside that range, falls back to the default with a warning, so a typo
    cannot switch smoothing off or make it run backwards.
    """
    try:
        value = float(_env(name, str(default)).strip())
    except ValueError:
        print(f"[Config] {name} is not a number — using {default}.")
        return default
    if not 0.0 <= value <= 1.0:
        print(f"[Config] {name} must be between 0 and 1 — using {default}.")
        return default
    return value


# NOTE: there is deliberately no TEXT_ONLY_MODE setting. The server once had a
# reduced mode that served only /analyze/text and loaded only RoBERTa, so it
# could run on a free tier that could not host the full stack. That deployment
# plan was abandoned, and the flag then survived as a second code path nothing
# exercised — half the routes had a disabled twin, the registry had two loading
# strategies, and the frontend guessed which it was talking to. Every mode is
# always available now.

# ── Auth ──────────────────────────────────────────────────────────────────────
# A comma-separated list of accepted keys. These are values YOU choose — they
# are not issued by any third party. Give each teammate their own so one can be
# revoked without disturbing the others.
#
#   API_KEYS=<key-for-you>,<key-for-teammate>
#
# Generate a strong one with:
#   python -c "import secrets; print('hma_' + secrets.token_urlsafe(32))"
#
# Never commit real key values — not in .env (gitignored), and not in a comment
# here. An empty set disables authentication entirely; api.py prints a loud
# warning at startup in that case so it can never happen silently.
_raw_keys = _env("API_KEYS") or _env("API_KEY")
API_KEYS: set = {k.strip() for k in _raw_keys.split(",") if k.strip()}

# ── LLM Forwarding ────────────────────────────────────────────────────────────
# Where completed emotion payloads are POSTed. Fire-and-forget: a slow or broken
# endpoint never blocks or fails the user's request.
LLM_ENDPOINT_URL: str = _env("LLM_ENDPOINT_URL")

# Optional shared secret for the LLM receiver. When set, every forwarded
# payload carries "Authorization: Bearer <token>". Agree the value with the LLM
# team; it is never logged.
LLM_ENDPOINT_TOKEN: str = _env("LLM_ENDPOINT_TOKEN")

# Seconds to wait for the receiver on each attempt.
LLM_FORWARD_TIMEOUT_SECONDS: int = _env_int("LLM_FORWARD_TIMEOUT_SECONDS", 5)

# Extra attempts after the first one fails with a network error, a 429 or a 5xx.
# 0 means try once. A 4xx other than 429 is never retried: the receiver has
# rejected the payload and sending it again would get the same answer.
LLM_FORWARD_RETRIES: int = _env_int("LLM_FORWARD_RETRIES", 2)

# Payloads waiting to be sent. If the receiver is down for a long time the
# queue fills and new payloads are dropped (and logged) instead of piling up in
# memory.
LLM_FORWARD_QUEUE_SIZE: int = _env_int("LLM_FORWARD_QUEUE_SIZE", 100)

# The UTC offset stamped on user_input.timestamp, written as +HH:MM or -HH:MM.
# The LLM side parses timestamps in local Pakistan time (for example
# 2026-12-11T12:10:00+05:00), so that is the default. The offset is always
# written out explicitly, so the moment in time stays unambiguous either way.
_raw_offset = _env("PAYLOAD_UTC_OFFSET", "+05:00").strip()


def _parse_utc_offset(text: str) -> int:
    """Returns the offset in minutes, falling back to +05:00 on a bad value."""
    import re
    match = re.fullmatch(r"([+-])(\d{2}):(\d{2})", text)
    if not match or int(match.group(2)) > 14 or int(match.group(3)) > 59:
        print(f"[Config] PAYLOAD_UTC_OFFSET '{text}' is not +HH:MM — using +05:00.")
        return 300
    sign = 1 if match.group(1) == "+" else -1
    return sign * (int(match.group(2)) * 60 + int(match.group(3)))


PAYLOAD_UTC_OFFSET_MINUTES: int = _parse_utc_offset(_raw_offset)

# NOTE: there is deliberately no ALLOW_LOCALHOST setting. Authentication used to
# be skipped for callers on a loopback address, which meant the auth path was
# the one path local testing never exercised — and behind a cloud proxy the
# socket peer is the proxy, sometimes itself on loopback, so switching it on in
# a deployment would have opened everything rather than nothing. Running here
# and running on a server now take the same path: present a key.

# ── Capacity ──────────────────────────────────────────────────────────────────
# These were previously read straight from os.environ inside routers/stream.py
# and mediapipe_analyzer.py, which quietly broke the rule this module documents:
# there should be exactly one place to look when behaviour depends on the
# environment. They live here now.
#
# The defaults suit a 4-core CPU box. All three are hardware-shaped — raising
# them without more cores makes things SLOWER, because Whisper and SpeechBrain
# already saturate a core each and simply contend when run in parallel.

# How many live calls may be in progress at once. A caller beyond this is
# refused with AT_CAPACITY rather than accepted into unusable latency.
MAX_ACTIVE_CALLS: int = _env_int("MAX_ACTIVE_CALLS", 2)

# Worker threads available for turn analysis across ALL live calls.
INFERENCE_WORKERS: int = _env_int("INFERENCE_WORKERS", 2)

# MediaPipe face landmarker instances in the shared pool. Each is cheap
# (~90ms to build, 3.8MB) but they compete for the same cores as everything else.
FACE_POOL_WORKERS: int = _env_int("FACE_POOL_WORKERS", 2)

# Frames per second the browser sends during a live call.
#
# The SERVER owns this number and announces it in the WebSocket handshake, so
# the browser follows rather than deciding for itself. It was previously
# hardcoded in frontend/app.js, which meant the server was smoothing face
# results against an assumed rate it had no way to verify — change one side and
# the other silently smoothed over the wrong duration.
#
# The face reading is a majority vote over the whole turn, so a higher rate adds
# cost without changing the answer much.
LIVE_VIDEO_FPS: int = _env_int("LIVE_VIDEO_FPS", 3)

# Use the trained face head and learned voice+face fusion promoted after the
# CREMA-D locked test (docs/FINAL_TEST_RESULTS.md). false restores the earlier
# blendshape rules and rule-based fusion without a code change.
USE_LEARNED_HEADS: bool = _env_bool("USE_LEARNED_HEADS", True)

# ── Emotion smoothing across turns ────────────────────────────────────────────
# A session's emotion is smoothed over its turns so one noisy turn does not flip
# the label. The smoothed scores are what the payload reports in
# emotion_probabilities, and dominant_emotion is picked from them, so the label,
# the probabilities and the confidence all describe the same reading.
#
# Weight of the CURRENT turn in the smoothed scores (the rest is the session's
# earlier smoothed scores):
#     smoothed = alpha * this_turn + (1 - alpha) * previous_smoothed
# 1.0 turns smoothing off (every turn stands alone, as before FYP 2 Phase 3).
# Lower values hold the label longer. The first turn of a session has no
# history, so it is never affected; the single-turn accuracy tests measure
# exactly that turn.
EMOTION_SMOOTHING_ALPHA: float = _env_fraction("EMOTION_SMOOTHING_ALPHA", 0.6)

# A clear new emotion switches the label at once instead of waiting for the
# history to fade. When this turn's winning family differs from the smoothed
# one and its own score reaches this value, the smoothing restarts from this
# turn. The score is the weighted share of evidence for that family across the
# available modalities (0.5 = at least half of this turn's evidence agrees).
EMOTION_SWITCH_SCORE: float = _env_fraction("EMOTION_SWITCH_SCORE", 0.5)

# Share of `confidence` that comes from this turn's evidence; the rest is how
# often the same family won in the last few turns (CONTRACT.md: 70% now,
# 30% recent). Unchanged from the old hard-coded value.
CONFIDENCE_CURRENT_WEIGHT: float = _env_fraction("CONFIDENCE_CURRENT_WEIGHT", 0.7)

# ── Logging ───────────────────────────────────────────────────────────────────
# When true, every outbound payload is printed in full. Useful while developing;
# in a deployment it writes users' transcribed speech into the server log, so it
# defaults off.
LOG_PAYLOADS: bool = _env_bool("LOG_PAYLOADS", False)

# When true, every analysed turn or upload appends one JSON line to
# data/diagnostics/turns.jsonl with what each modality said (text, voice,
# voice head, face rules, face head, AV fusion) and the face blendshape
# statistics the face head read. For diagnosing accuracy on real microphone and
# webcam input on your own machine. It stores the transcript, so it defaults
# off and should stay off in a deployment.
DIAG_LOG: bool = _env_bool("DIAG_LOG", False)

# The application targets English; both ASR paths must produce English input
# for the English GoEmotions classifier. Beam search trades CPU time for a
# broader decoding search. Validate latency before raising it further.
ASR_LANGUAGE = "en"
ASR_BEAM_SIZE: int = max(1, _env_int("ASR_BEAM_SIZE", 5))
