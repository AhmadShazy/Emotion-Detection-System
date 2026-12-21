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


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)).strip())
    except ValueError:
        print(f"[Config] {name} is not a number — using {default}.")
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


def _env_weight(name: str, default: float) -> float:
    """
    Reads a weight: any number 0.0 or above. A value that is not a number, is
    negative, or is not finite falls back to the default with a warning, so a
    typo cannot make a modality vote AGAINST its own reading.
    """
    try:
        value = float(_env(name, str(default)).strip())
    except ValueError:
        print(f"[Config] {name} is not a number — using {default}.")
        return default
    if not (value >= 0.0 and value != float("inf")):
        print(f"[Config] {name} must be 0 or more — using {default}.")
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

# ── Sessions (flaw #14, FYP 2 Phase 4) ───────────────────────────────────────
# Sessions live in this process's memory. Callers may keep choosing their own
# session_id (Shazy's choice, so the LLM side cannot break), but the id must be
# 1-128 characters of letters, digits, "-" or "_", and at most MAX_SESSIONS
# exist at once. When full, the session idle the longest is dropped to make
# room. Because sessions are in memory, Cloud Run must run with
# --max-instances=1 (see deploy/README.md); a second instance would not see
# the first one's sessions.
MAX_SESSIONS: int = _env_int("MAX_SESSIONS", 1000)

# Worker threads available for turn analysis across ALL live calls.
INFERENCE_WORKERS: int = _env_int("INFERENCE_WORKERS", 2)

# MediaPipe face landmarker instances in the shared pool. Each is cheap
# (~90ms to build, 3.8MB) but they compete for the same cores as everything else.
FACE_POOL_WORKERS: int = _env_int("FACE_POOL_WORKERS", 2)

# ── Live vs upload consistency ────────────────────────────────────────────────
# The same words, voice and face should get the same answer whether they arrive
# as an uploaded file or through a live call. Every setting that decides how
# much of the input each model sees lives here, side by side, so a difference
# between the two paths is a visible choice and never a constant buried in one
# file (flaw #10 / #18). docs/LIVE_VS_UPLOAD.md lists what matches, what still
# differs, and the measurements behind each choice.

# Frames per second the face reading samples from an UPLOADED video.
#
# The trained face head (crema_face_head_v1) was fitted on blendshape mean/std
# features taken at 5 fps (training/features.py), so uploads stay at 5.
# It used to be FRAME_SAMPLE_FPS, hard-coded in src/video/ingest.py.
UPLOAD_VIDEO_FPS: int = max(1, _env_int("UPLOAD_VIDEO_FPS", 5))

# Frames per second the browser sends during a live call.
#
# The SERVER owns this number and announces it in the WebSocket handshake, so
# the browser follows rather than deciding for itself. It was previously
# hardcoded in frontend/app.js, which meant the server was smoothing face
# results against an assumed rate it had no way to verify — change one side and
# the other silently smoothed over the wrong duration.
#
# Default 5, the same as UPLOAD_VIDEO_FPS and the rate the face head was
# trained on, so a live turn and an upload of the same footage are read the
# same way. It was 3 for speed until a check on 200 CREMA-D validation clips
# (docs/LIVE_VS_UPLOAD.md) found 3 fps agreed with 5 fps on only 88% of clips
# and scored 53.0% vs 57.0%. The cost is about two thirds more face work per
# live turn (MediaPipe runs once per frame). Set 3 here if a slow machine
# cannot keep up.
LIVE_VIDEO_FPS: int = max(1, _env_int("LIVE_VIDEO_FPS", 5))

# Seconds of audio the voice-emotion model (SpeechBrain) reads, taken from the
# END of the clip. Used by BOTH paths, so a 15-second recording gets the same
# voice reading whether it is uploaded or spoken in a live call.
#
# SER cost grows with input length (measured ~250 ms per second of audio), and
# how someone finishes a thought carries the emotion better than how they began
# it. Uploads used to read the whole file (up to 30 s of video) while live read
# only the last 6 s, so long clips could get a different voice label by mode.
# 0 or less means "no limit" for both paths. It used to be SER_MAX_SECONDS,
# hard-coded in src/streaming/call_session.py and applied to live only.
SER_MAX_SECONDS: float = _env_float("SER_MAX_SECONDS", 6.0)

# Speech-to-text model size per path. These DELIBERATELY differ, for speed.
#
#   live   : faster-whisper, int8 on CPU. Answers must arrive within a second
#            or two of the caller pausing.
#   upload : openai-whisper, float32. The user is already waiting on an upload,
#            and accuracy matters more than a second or two.
#
# Measured on 30 CREMA-D validation sentences (docs/evaluation/asr_validation.json,
# 4 CPU threads): live tiny int8 = 11.6% word error rate, 1.11 s median;
# upload base = 2.3% WER, 4.59 s median; faster-whisper base int8 = 8.1% WER,
# 3.08 s median. Running base live would roughly triple the wait per turn, so
# the live path keeps tiny. Both are read by src/core/model_registry.py and
# scripts/download_models.py, so changing one here changes what is loaded
# and what is downloaded.
LIVE_ASR_MODEL: str = _env("LIVE_ASR_MODEL", "tiny").strip() or "tiny"
UPLOAD_ASR_MODEL: str = _env("UPLOAD_ASR_MODEL", "base").strip() or "base"

# Use the trained face head and learned voice+face fusion promoted after the
# CREMA-D locked test (docs/FINAL_TEST_RESULTS.md). false restores the earlier
# blendshape rules and rule-based fusion without a code change.
USE_LEARNED_HEADS: bool = _env_bool("USE_LEARNED_HEADS", True)

# ── Voice classes (flaw #7) ───────────────────────────────────────────────────
# The voice-only reading (no face in the turn) comes from SpeechBrain, which
# knows four emotions: happy, angry, neutral, sad. The CREMA-D voice head reads
# the same embedding and also knows fear and disgust. src/core/voice_classes.py
# explains the two ways of combining them:
#     speechbrain  four classes, exactly as before
#     blend        VOICE_CLASS_WEIGHT * SpeechBrain + (1 - weight) * head
#     graft        SpeechBrain's four-way split plus the head's fear/disgust
#                  mass times VOICE_CLASS_WEIGHT
# Needs USE_LEARNED_HEADS=true (the head must run). A turn with a face uses the
# learned voice+face head instead, which already knows six classes, so these
# settings only change turns without a face. Chosen on held-out CREMA-D
# validation actors by scripts/measure_voice_classes.py (docs/VOICE_CLASSES.md):
# graft 1.0 passed the acceptance rule on validation (macro F1 0.30 -> 0.44)
# but failed it on the fusion_train actors (happy F1 fell 0.07), so the default
# stays "speechbrain". VOICE_CLASSES=graft with VOICE_CLASS_WEIGHT=1.0 turns it on.
VOICE_CLASSES: str = (_env("VOICE_CLASSES", "speechbrain").strip().lower() or "speechbrain")
if VOICE_CLASSES not in ("speechbrain", "blend", "graft"):
    print(f"[Config] VOICE_CLASSES must be speechbrain, blend or graft — using speechbrain.")
    VOICE_CLASSES = "speechbrain"
VOICE_CLASS_WEIGHT: float = _env_weight("VOICE_CLASS_WEIGHT", 1.0)

# ── Experimental bake-off models (docs/MODEL_BAKEOFF.md) ──────────────────────
# Switches for trying the December 2026 bake-off winners next to the served
# models. All default to what is served today; none of them is promoted. They
# need scripts/download_bakeoff_models.py and `pip install funasr emotiefflib`.
# See src/core/bakeoff_models.py. FACE_MODEL and VOICE_MODEL also need
# USE_LEARNED_HEADS=true.
def _env_choice(name: str, choices: tuple) -> str:
    """One of `choices`; anything else falls back to the first with a warning."""
    value = _env(name, choices[0]).strip().lower() or choices[0]
    if value not in choices:
        print(f"[Config] {name} must be one of {', '.join(choices)} — using {choices[0]}.")
        return choices[0]
    return value


#   blendshape  MediaPipe blendshapes through the served face head
#   emotieff    EmotiEffLib face-image features + the same blendshapes
FACE_MODEL: str = _env_choice("FACE_MODEL", ("blendshape", "emotieff"))
#   speechbrain the served four-class SpeechBrain label
#   sb_e2v      six-class head on SpeechBrain + emotion2vec+ base embeddings
VOICE_MODEL: str = _env_choice("VOICE_MODEL", ("speechbrain", "sb_e2v"))
#   whisper     faster-whisper LIVE_ASR_MODEL
#   sensevoice  SenseVoice-Small (live calls only; uploads stay on Whisper)
LIVE_ASR_ENGINE: str = _env_choice("LIVE_ASR_ENGINE", ("whisper", "sensevoice"))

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

# ── Fusion weights ────────────────────────────────────────────────────────────
# How much each modality counts when text, voice and face are combined into one
# reading (src/streaming/emotion_state_manager.py, fuse()). These were numbers
# written straight into the fusion code with no record of where they came from
# (flaw #11). They live here now, with the defaults left exactly as they were,
# and docs/FUSION_TUNING.md records how they were checked against held-out
# CREMA-D validation actors.
#
# A modality's vote weight in one turn is:
#     base weight x trust x reliability (x conflict factor, rule path only)
# Only the RATIOS between modalities matter: fusion divides by the total weight,
# so 0.4/0.3/0.3 and 4/3/3 give identical results. A turn with only one
# modality is never affected by these numbers.
#
# Base weight of each modality. Hand-set in the original design: voice a little
# ahead of face and text because tone of voice is the hardest signal to fake.
# Checked 2026-12-18 on CREMA-D validation actors (docs/FUSION_TUNING.md):
# face 0.5 gained only +0.87 accuracy points, under the 1-point bar set before
# the run, so the defaults stay. Text weight cannot be judged on CREMA-D (its
# sentences carry no emotion by design).
FUSION_WEIGHT_VOICE: float = _env_weight("FUSION_WEIGHT_VOICE", 0.4)
FUSION_WEIGHT_FACE: float = _env_weight("FUSION_WEIGHT_FACE", 0.3)
FUSION_WEIGHT_TEXT: float = _env_weight("FUSION_WEIGHT_TEXT", 0.3)

# Trust in each modality's model, multiplied into the same weight. Kept apart
# from the base weight because it describes the MODEL (how far its scores can
# be believed), while the base weight describes the SIGNAL. RoBERTa is trusted
# fully; the SpeechBrain voice model and the face reading a little less.
# Hand-set; see docs/FUSION_TUNING.md.
FUSION_TRUST_VOICE: float = _env_weight("FUSION_TRUST_VOICE", 0.9)
FUSION_TRUST_FACE: float = _env_weight("FUSION_TRUST_FACE", 0.8)
FUSION_TRUST_TEXT: float = _env_weight("FUSION_TRUST_TEXT", 1.0)

# When face and voice disagree in a known pattern (masked anger, suppressed
# frustration, masked sadness, internal sadness), the side that is harder to
# fake has its weight multiplied by CONFLICT_TRUSTED_FACTOR and the other side
# by CONFLICT_DOUBTED_FACTOR. Voice is trusted for the first three, face for
# internal sadness (where the doubted factor is not applied, as before).
# Only used by the rule-based voice+face path (USE_LEARNED_HEADS=false, or a
# turn where a head did not run). The learned voice+face head was trained on
# these disagreements, so it gets no reweighting. 1.0 and 1.0 switch it off.
CONFLICT_TRUSTED_FACTOR: float = _env_weight("CONFLICT_TRUSTED_FACTOR", 1.5)
CONFLICT_DOUBTED_FACTOR: float = _env_weight("CONFLICT_DOUBTED_FACTOR", 0.5)

# Words-vs-voice pattern "possible_sarcasm" (flaw #7): reported when the voice
# reads angry and the text model puts at least this share of its mass on the
# happy family ("Fine, really. Great." in an angry voice). Detection only: it
# reweights nothing. Hand-set; no sarcasm-labelled speech was available to
# tune it, so docs/VOICE_CLASSES.md reports only how often it fires on CREMA-D.
SARCASM_TEXT_SHARE: float = _env_fraction("SARCASM_TEXT_SHARE", 0.5)

# Text reliability (signal quality, src/streaming/unified_pipeline.py,
# build_text_state). A message with fewer than TEXT_SHORT_WORDS words counts
# at TEXT_SHORT_RELIABILITY of its weight ("ok", "fine" carry little emotion);
# a "!" or "?" adds TEXT_PUNCTUATION_BONUS back (capped at 1.0), because
# punctuation is itself emotional evidence. Set TEXT_SHORT_RELIABILITY=1.0 and
# TEXT_PUNCTUATION_BONUS=0 to treat every message the same.
TEXT_SHORT_WORDS: int = max(0, _env_int("TEXT_SHORT_WORDS", 3))
TEXT_SHORT_RELIABILITY: float = _env_fraction("TEXT_SHORT_RELIABILITY", 0.7)
TEXT_PUNCTUATION_BONUS: float = _env_fraction("TEXT_PUNCTUATION_BONUS", 0.2)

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
# ASR_BEAM_SIZE is the LIVE call's beam (faster-whisper tiny).
ASR_BEAM_SIZE: int = max(1, _env_int("ASR_BEAM_SIZE", 5))

# Upload beam (openai-whisper base, /analyze/voice and /analyze/video), set
# apart from the live one in FYP 2 Phase 4 (flaw #16). Uploads run one at a
# time behind _WHISPER_LOCK (it must stay: without it two users' transcripts
# mix), so a shorter transcription shortens everyone's queue.
# Measured with scripts/measure_upload_speed.py on the 30 CREMA-D validation
# clips, laptop CPU, 4 threads (docs/UPLOAD_SPEED.md):
#   beam 5: WER 2.31%, median 2.97 s, p95 6.13 s
#   beam 2: WER 1.73%, median 2.86 s, p95 3.71 s
#   beam 1: WER 2.89%, median 2.20 s, p95 2.36 s
# The rule fixed before measuring (WER rise <= 1.0 point AND median >= 25%
# faster) picked beam 1. Set UPLOAD_ASR_BEAM_SIZE=5 to restore the old value.
UPLOAD_ASR_BEAM_SIZE: int = max(1, _env_int("UPLOAD_ASR_BEAM_SIZE", 1))
