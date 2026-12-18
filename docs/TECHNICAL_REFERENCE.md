---
title: "Emotion Detection System — Technical Reference"
subtitle: "Models, architecture and infrastructure · Input module of the Humanoid Assistant (LUMINA) · Final Year Project"
---

**Repository:** AhmadShazy/Emotion-Detection-System · **Contract version 1.6.2** · **18 December 2026**

This file is the source of `docs/Technical-Reference.pdf`. Edit this file and
rebuild the PDF with `python scripts/build_technical_reference.py`. It replaces
the 3 September 2026 edition, which described contract v1.2.

## 1. What this module is

This system reads human emotion from four kinds of input and emits one stable
JSON payload (the contract). It is the input stage of a three-part project:

| Stage | Responsibility | Owner |
|---|---|---|
| Input module | Captures nothing itself. Analyses text, audio, video and live streams sent by a browser; fuses the modalities; emits the contract and pushes it to the LLM stage. | This repository |
| LLM brain | Consumes the contract and decides what to say. | Team member |
| Avatar output | Renders the reply. | Team member |

The defining architectural constraint: **the server owns no camera and no
microphone.** All audio and video is captured in the user's browser and
uploaded or streamed. This is what lets many people use one deployed instance
at once.

## 2. Models in use

All models run on CPU.

| Purpose | Model | Identifier / variant |
|---|---|---|
| Text emotion | RoBERTa (GoEmotions) | `SamLowe/roberta-base-go_emotions`, first 512 tokens |
| Speech emotion (voice label) | SpeechBrain wav2vec2 | `speechbrain/emotion-recognition-wav2vec2-IEMOCAP` |
| Face expression features | MediaPipe FaceLandmarker | `face_landmarker.task` (float16), 52 blendshapes per frame |
| Face emotion | Trained face head | `crema_face_head_v1` on blendshape statistics, trained on CREMA-D |
| Voice + face fusion | Trained fusion head | learned voice+face fusion, trained on CREMA-D |
| Speech to text, uploads | OpenAI Whisper | `base`, beam 1 (`UPLOAD_ASR_BEAM_SIZE`) |
| Speech to text, live call | faster-whisper (CTranslate2) | `tiny`, int8, beam 5 (`ASR_BEAM_SIZE`) |

The face head and the learned voice+face fusion were promoted after a one-time
locked test on 1,229 CREMA-D clips from 15 unseen actors (13 December 2026):
face 36.4% → 59.6% accuracy, voice+face 38.4% → 66.0%. The voice-only label
stays on SpeechBrain because the trained voice head failed the sadness check.
`USE_LEARNED_HEADS=false` restores the earlier blendshape rules. Details:
`docs/FINAL_TEST_RESULTS.md`.

Text emotion on the GoEmotions evaluation (`scripts/evaluate_text_emotion.py`):
72.21% accuracy, macro F1 0.655 over the seven emotion families.

**Class coverage.** RoBERTa has 28 labels; SpeechBrain has 4 (happy, angry,
neutral, sad); the face head has 6 (it never outputs surprised). All of them
are mapped through one fixed table (`src/core/emotion_labels.py`) into seven
families and the 15 payload labels. An optional six-class voice reading
(`VOICE_CLASSES=graft`) exists but is off by default (`docs/VOICE_CLASSES.md`).

## 3. Architecture

Four analysis paths converge on one function that builds the payload
(`process_and_print_unified_json` in `src/streaming/unified_pipeline.py`).
Because there is exactly one builder, the modes cannot drift apart in what
they emit.

| Mode | Input | Models used | Transport |
|---|---|---|---|
| Text | Typed message (up to 4,096 characters) | RoBERTa | `POST /analyze/text` |
| Voice | Recorded or uploaded WAV | SpeechBrain + Whisper base + RoBERTa | `POST /analyze/voice` |
| Video | Recorded or uploaded video | MediaPipe + face head + SpeechBrain + Whisper base + RoBERTa + fusion head | `POST /analyze/video` |
| Live call | Browser mic + camera in real time | MediaPipe + face head + SpeechBrain + faster-whisper + RoBERTa + fusion head | WebSocket `/ws/stream` |

**Processing chain:** browser capture → upload or stream → decode (ffmpeg) →
[face | speech emotion | speech to text → text emotion] → fusion engine → LLM
adapter → JSON contract → response body **and** push to the LLM endpoint.

Face, speech emotion and speech to text run concurrently. Uploads and the live
call now read the same window for speech emotion (the last 6 seconds,
`SER_MAX_SECONDS`) and sample video at the same rate (5 fps), so one input gets
one reading in both modes (`docs/LIVE_VS_UPLOAD.md`). They still use different
speech-to-text models on purpose: live latency against upload accuracy.

| Module | Responsibility |
|---|---|
| `api.py` | FastAPI entry point, API-key gate, static front end, health |
| `routers/` | One router per mode, plus `/mock`; `routers/errors.py` gives safe 500s |
| `src/core/config.py` | The only module that reads environment variables (enforced by a test) |
| `src/core/model_registry.py` | Loads all models once at startup and shares them |
| `src/core/emotion_labels.py` | The one label table: model labels → 7 families → 15 payload labels |
| `src/core/crema_heads.py` | Face head and learned voice+face fusion |
| `src/video/ingest.py` | ffmpeg/ffprobe wrapper: validation, frames, 16 kHz audio |
| `src/faceexpression/mediapipe_analyzer.py` | Landmarker pool and one shared frame loop for upload and live |
| `src/streaming/turn_detector.py` | Live speech turns with an adaptive noise floor |
| `src/streaming/call_session.py` | Per-connection live-call state |
| `src/streaming/emotion_state_manager.py` | Fusion engine: soft voting, smoothing, conflicts |
| `src/streaming/llm_adapter.py` | Tone rules and the final payload |
| `src/streaming/unified_pipeline.py` | Sessions and the single convergence point |
| `src/streaming/llm_forwarder.py` | Background queue that pushes payloads to the LLM endpoint |

## 4. Fusion engine

Decision-level late fusion with **soft voting**: each available modality
contributes its full probability distribution, not only its top label.

| Modality | Base weight | Trust | Setting names |
|---|---|---|---|
| Voice | 0.40 | 0.90 | `FUSION_WEIGHT_VOICE`, `FUSION_TRUST_VOICE` |
| Face | 0.30 | 0.80 | `FUSION_WEIGHT_FACE`, `FUSION_TRUST_FACE` |
| Text | 0.30 | 1.00 | `FUSION_WEIGHT_TEXT`, `FUSION_TRUST_TEXT` |

Each modality's distribution is weighted by base weight × reliability × trust.
Voice reliability is 1.0 once speech passed the silence gate (its confidence
enters once, through the probabilities). Text reliability is lower for very
short messages (`TEXT_SHORT_*`). These values are documented heuristics; a
tuning run on CREMA-D validation did not beat them by the required margin, so
the defaults were kept (`docs/FUSION_TUNING.md`). When voice and face are both
present and the learned heads are on, the trained fusion head reads them.

The winning **family** is picked first, then the specific label inside it.
A modality that did not run is `unavailable`, never a neutral vote.

**Smoothing across turns.** Scores are smoothed per session (60% this turn,
40% earlier, `EMOTION_SMOOTHING_ALPHA`). The label, the probabilities and the
confidence all come from the same smoothed scores. A clear new emotion (at
least half the turn's evidence, `EMOTION_SWITCH_SCORE`) takes over at once.
The first turn of a session is unsmoothed.

### Conflict detection

| Type | Face | Voice | Observed pattern |
|---|---|---|---|
| `masked_anger` | happy | angry | Positive face, angry voice |
| `suppressed_frustration` | neutral | angry | Neutral face, angry voice |
| `masked_sadness` | happy | sad | Positive face, sad voice |
| `internal_sadness` | sad | neutral | Sad face, level voice |
| `possible_sarcasm` | — | angry | Words read positive, voice reads angry (no camera needed) |

On the rule-based path a face/voice conflict reweights toward the trusted
modality (×1.5) and away from the other (×0.5). `possible_sarcasm` is detection
only and does not change the scores. These are names for prediction patterns,
not proof of hidden feelings.

## 5. Output contract (v1.6.2)

Every mode emits the same eight top-level keys, always present, never null.
Full specification: `contract/CONTRACT.md`. Frozen examples:
`contract/payloads/` (11 files), served by `/mock` without loading models.

| Key | Contents |
|---|---|
| `session_id` | Conversation identifier; keeps smoothing alive across turns |
| `request_id` | Echoed from the request, or generated (`turn-` + 12 hex) |
| `user_input` | `text` (may be empty) and `timestamp` with offset (`+05:00` by default) |
| `emotion_analysis` | `dominant_emotion`, `confidence`, `dominant_confidence` (= confidence), 15 `emotion_probabilities` |
| `tone_analysis` | `tone` (one of 13) and its heuristic `confidence` |
| `conflict_analysis` | `detected`, `type`, `details` |
| `context` | `{"conversation_history": []}`, always empty |
| `conversation_context` | `{"turns": []}`, always empty |

**15 probability keys:** happy, sad, angry, surprised, neutral, empathetic,
concerned, fear, disgust, shame, guilt, anxiety, frustration, joy, calm.
`empathetic` is always 0.0; `calm` and `concerned` are no longer produced
(v1.6) but stay as keys.

**13 tones:** frustrated, hostile, tense, panicked, nervous, somber,
reflective, amazed, excited, cheerful, measured, conversational, neutral.
A weak reading (confidence below 0.35, no conflict) gets the milder tone.

**Delivery.** Pull: the payload is the HTTP response body of `/analyze/*`.
Push: every mode, including each live-call turn, queues the same payload for
`LLM_ENDPOINT_URL` (background thread, optional `Authorization: Bearer`,
5 s timeout, 2 retries on network errors, 429 and 5xx). A slow LLM endpoint
never blocks the user's request.

Consumer notes: branch on `conflict_analysis.detected` before reading
confidence thresholds (conflicts score low by construction), and accept
`possible_sarcasm` as a `type` value.

## 6. API surface

| Endpoint | Method | Purpose | Auth |
|---|---|---|---|
| `/analyze/text` | POST | Text emotion | Key |
| `/analyze/voice` | POST | WAV upload, normalised to 16 kHz mono | Key |
| `/analyze/video` | POST | Video upload, frames plus audio | Key |
| `/ws/stream` | WS | Live call, binary audio and video frames | Key |
| `/mock/scenarios`, `/mock/payload/{name}` | GET | Frozen contract examples, no models | Key |
| `/mock/emit/{name}` | POST | Push one frozen example to `LLM_ENDPOINT_URL` | Key |
| `/health` | GET | Model status for platform probes | Public |
| `/` | GET | Browser front end | Public |

Authentication is a shared key in the `X-API-Key` header, or `?api_key=` on the
WebSocket. There is no exemption for local requests.

**Errors (Phase 4 hardening).**

- Unexpected failures return 500 with a fixed sentence and a reference id; the
  exception and traceback stay in the server log only.
- Unreadable uploads return 400 without tool output or server paths.
- `/analyze/text` returns 503 when the text model is not loaded, instead of a
  fake neutral reading.
- A malformed `session_id` returns 400 (live call: `INVALID_SESSION_ID`, socket
  closes with 1008).

**Privacy.** Uploaded audio and video are written to a temporary location only
because the decoders need a path, and every file (including converted copies)
is deleted when the request ends, on success or failure. Transcripts are not
stored unless `DIAG_LOG=true` (development only).

**Live-call wire protocol.** Audio frames start with `0x01` (16 kHz signed
16-bit PCM); video frames start with `0x02` (JPEG at the server-announced rate,
default 5 fps); JSON text frames carry the handshake, stop and typed status or
error codes.

## 7. Operational parameters

| Parameter | Value | Meaning |
|---|---|---|
| `AUDIO_SAMPLE_RATE` | 16,000 Hz | Required by wav2vec2; enforced on every path |
| `MAX_VIDEO_SECONDS` | 30 s | Upload analysis window |
| `UPLOAD_VIDEO_FPS` / `LIVE_VIDEO_FPS` | 5 / 5 fps | Face frame rate, uploads and live |
| `SER_MAX_SECONDS` | 6 s | Audio (the last 6 s) sent to speech emotion, both modes |
| `UPLOAD_ASR_MODEL` / `LIVE_ASR_MODEL` | base / tiny | Speech-to-text models |
| `UPLOAD_ASR_BEAM_SIZE` / `ASR_BEAM_SIZE` | 1 / 5 | Beam widths, uploads / live |
| `MAX_TURN_SECONDS` | 20 s | Longest live speaking turn |
| `TRAILING_SILENCE_SECONDS` | 0.9 s | Silence that closes a turn |
| `MIN_ABSOLUTE_THRESHOLD` | 0.002 RMS | Shared definition of silence |
| `MAX_ACTIVE_CALLS` | 2 | Concurrent live calls per process |
| `INFERENCE_WORKERS` / `FACE_POOL_WORKERS` | 2 / 2 | Analysis threads / face landmarker instances |
| `MAX_FRAME_BYTES` | 512 KB | Largest accepted video frame |
| `SESSION_TIMEOUT_MINUTES` | 30 | Idle session expiry |
| `MAX_SESSIONS` | 1,000 | Sessions kept in memory; the idlest is dropped when full |
| `EMOTION_SMOOTHING_ALPHA` | 0.6 | Weight of the current turn in smoothing |

**Upload speed.** Upload transcriptions run one at a time behind a lock that
must stay (without it two users' transcripts can mix). Beam 1 instead of 5 was
measured on 30 CREMA-D validation clips: 26% faster median (2.97 s → 2.20 s),
p95 6.13 s → 2.36 s, word error rate 2.31% → 2.89% (`docs/UPLOAD_SPEED.md`).

## 8. Infrastructure and deployment

| Aspect | Detail |
|---|---|
| Runtime | Python 3.10, FastAPI, uvicorn (single worker) |
| System dependencies | ffmpeg and ffprobe; OpenGL/EGL and PortAudio libraries |
| Dependency pinning | `requirements.lock` |
| Container | `python:3.10-slim`, models baked into the image |
| Build pipelines | GitHub Actions to GHCR (`.github/workflows/build-image.yml`), Cloud Build to Artifact Registry (`cloudbuild.yaml`) |

Models are baked into the image because a missing model does not crash the
server, so downloading at boot would make correctness depend on the network.
The build verifies the image offline: every model loaded, ffmpeg present, the
MediaPipe file present, torch CPU build.

| Requirement | Value | Why |
|---|---|---|
| Memory | 4 GB minimum | Measured resident memory was about 1.5 GB in September; 2 GB tiers do not fit |
| Architecture | linux/amd64 | ARM needs a rebuild |
| HTTPS | Required | Browsers expose camera and microphone only in a secure context |
| Instances | **One** (`--max-instances=1`) | Sessions, smoothing and the call counter live in process memory |
| Request timeout | Raised from the default | Platform timeouts apply to WebSockets |

## 9. Testing and quality controls

414 automated tests (`pytest`); 5 are marked `live` and load every model.
Most run in seconds without models. Main suites:

| Suite | Covers |
|---|---|
| `test_contract.py` | Payload shape, all keys, 15 classes, probabilities sum, architecture rules |
| `test_fusion.py`, `test_fusion_config.py`, `test_smoothing.py`, `test_label_space.py` | Soft voting, conflict types, settings, smoothing, the one label table |
| `test_face_confidence.py`, `test_tone_rules.py`, `test_voice_classes.py` | Face confidence scale, tone rules, six-class voice option |
| `test_llm_forwarder.py` | Push delivery: queue, retries, auth header |
| `test_live_stream.py`, `test_live_upload_alignment.py` | Turn detection, WebSocket round trip, live/upload alignment |
| `test_upload_hygiene.py`, `test_sessions_hardening.py` | No files left on disk, safe errors, session checks, upload beam |
| `test_auth.py`, `test_video_upload.py` | API-key gate, upload validation |
| `test_crema_heads.py`, `test_model_accuracy.py`, training suites | Trained heads, model inputs, training pipeline guards |

Architecture rules checked as tests: only `config.py` reads environment
variables; the silence threshold is shared between upload and live; the
SpeechBrain compatibility patches exist in one place.

## 10. Status (18 December 2026)

| Item | State |
|---|---|
| Text, voice, video, live call | Working and tested end to end |
| Output contract | v1.6.2; frozen examples via `/mock` |
| Push delivery to the LLM stage | All four modes |
| FYP 2 Phase 1 (data flow) | Done: soft voting, one label space, unavailable modalities, forwarder |
| FYP 2 Phase 2 (extra payload signals, v1.7) | Parked; needs the LLM-side teammate's agreement first |
| FYP 2 Phase 3 (consistency and tuning) | Done: smoothing, live/upload alignment, face confidence, settings, sarcasm |
| FYP 2 Phase 4 (cleanup and hardening) | Done: upload files deleted, safe errors, sessions, dead code, upload speed, this document |
| Public deployment | Not yet live |

Open items: the face head never predicts surprised; tone confidence is a
heuristic; conflict reweighting needs labelled multimodal data; all accuracy
figures come from acted CREMA-D clips and GoEmotions text, not natural
microphone or webcam input. The engineering backlog is in `BACKLOG.md`.
