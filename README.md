# Emotion Detection System

<div align="center">
  <img src="https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/Python_3.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Vanilla_JS-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="Vanilla JS">
</div>

<br/>

Reads human emotion from text, voice, video and a live video call, and emits one
stable JSON contract. This is the **input stage** of a three-part project:

```
[ input module: this repo ] -> [ LLM brain ] -> [ avatar output ]
```

**The server owns no camera and no microphone.** Everything is captured in the
user's browser and uploaded. That is what allows many people to use one deployed
instance at once — a server-side capture device would limit the whole system to
one user on one machine.

---

## The four modes

| Mode | Input | Models used | Endpoint |
|---|---|---|---|
| Text | Typed message | RoBERTa | `POST /analyze/text` |
| Voice | Recorded or uploaded WAV | SpeechBrain + Whisper + RoBERTa | `POST /analyze/voice` |
| Video | Recorded or uploaded file | MediaPipe + SpeechBrain + Whisper + RoBERTa | `POST /analyze/video` |
| Live call | Real-time mic + camera | MediaPipe + SpeechBrain + faster-whisper + RoBERTa | `WS /ws/stream` |

All four converge on one payload builder, so they cannot drift apart in what
they emit.

## Models

| Purpose | Model | Identifier |
|---|---|---|
| Text emotion | RoBERTa go_emotions | `SamLowe/roberta-base-go_emotions` |
| Speech emotion | SpeechBrain wav2vec2 | `speechbrain/emotion-recognition-wav2vec2-IEMOCAP` |
| Speech to text (uploads) | OpenAI Whisper | `base` |
| Speech to text (live) | faster-whisper | `tiny`, int8 |
| Face expression | MediaPipe FaceLandmarker | `face_landmarker.task` |
| Face emotion and voice+face fusion | Small trained classifiers on the features above | `src/core/models/crema_heads_v1.json` |

All run on CPU. The downloaded checkpoints are used without local fine-tuning.
The face emotion and the combined voice+face reading come from small
classifiers trained on CREMA-D and promoted after a one-time locked test
(face 36% to 60% accuracy, voice+face 38% to 66%). The voice-only label still
comes from SpeechBrain directly. `USE_LEARNED_HEADS=false` restores the earlier
face rules and rule-based fusion. See the [final test results](docs/FINAL_TEST_RESULTS.md).
The application targets English. Speech recognition uses explicit English and
beam search (`ASR_BEAM_SIZE=5`, configurable); live decoding also uses VAD.
Uploads decode greedily (`UPLOAD_ASR_BEAM_SIZE=1`), measured 26% faster for
+0.6 points word error, see `docs/UPLOAD_SPEED.md`.

The September accuracy review corrected text label mapping, speech preprocessing,
face rules and fusion confidence handling. On all 5,427 official GoEmotions test
examples, top-1 seven-core emotion accuracy improved from **66.41% to 71.73%**.
This is a text-pipeline result, not a multimodal accuracy claim. Face rules and
voice/fusion accuracy still need labeled target-domain evaluation. See the
[model review, measurements and reproduction commands](docs/MODEL_ACCURACY_REVIEW.md).

The public-data pilot and full-development run are complete and independently
audited. The full export contains 6,213 feature records and 1,224 validation
predictions. Face and AV-fusion accuracy improved over their original baselines;
voice sadness and other class regressions still prevent automatic replacement.
See the [full-data results](docs/FULL_DATA_RESULTS.md) and
[earlier pilot](docs/COLAB_PILOT_RESULTS.md).
The [subsequent actor-grouped comparison](docs/REGRESSION_FOLLOWUP_RESULTS.md)
raised overall accuracy further but still failed the per-emotion research
checks. Its exported prediction chain was independently reproduced; it is
retained as experimental evidence, not an activated model.
The [small nonlinear comparison](docs/NONLINEAR_SCREEN_RESULTS.md) is complete
too, with all 12 training-fold prediction sets verified. It documents a
one-example baseline-precision problem in the provisional acceptance rule;
that rule must be revised before production selection. It was revised, and the
[final locked test](docs/FINAL_TEST_RESULTS.md) promoted the face and
voice+face classifiers; the voice classifier was not promoted.

The experiment is packaged in a self-contained
[Colab notebook](notebooks/Emotion_Accuracy_Colab.ipynb), with public CREMA-D
downloads, separate actors for training/validation/testing, and experimental
voice, face and audiovisual fusion classifiers. See the
[training guide](docs/PUBLIC_DATA_TRAINING.md) for scope and validation rules.

---

## Setup

### Prerequisites

- **Python 3.10**
- **ffmpeg** on PATH — not optional. Audio and video decoding shell out to
  `ffmpeg` and `ffprobe`.
  - Windows: `winget install Gyan.FFmpeg`
  - Debian/Ubuntu: `apt install ffmpeg`
  - macOS: `brew install ffmpeg`

No microphone or webcam is needed on the machine running the server.

### Install

```bash
git clone https://github.com/AhmadShazy/Emotion-Detection-System.git
cd Emotion-Detection-System
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.lock
```

Install `requirements.lock`, not `requirements.txt`. The lock pins the exact
versions the test suite passes against; the unpinned file resolves differently
on different days, and this system fails *silently* when that happens — see the
header of `requirements.lock`.

### Download the models

```bash
python scripts/download_models.py
```

Roughly 1.7 GB, fetched once. The script exits non-zero if anything is missing,
so a partial download cannot pass unnoticed.

### Configure

```bash
cp .env.example .env
```

Then set `API_KEYS` in `.env` to a key of your choosing:

```bash
python -c "import secrets; print('hma_' + secrets.token_urlsafe(32))"
```

**Every request needs that key, including from this machine.** There is no
exemption for local callers — a bypass would mean the authentication path is the
one path local testing never exercises.

---

## Run

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000> and enter your API key when the page asks.

Startup takes 20–90 seconds while the five models load.

---

## API

| Method | Endpoint | Description | Auth |
|---|---|---|---|
| `POST` | `/analyze/text` | Emotion from a string | Key |
| `POST` | `/analyze/voice` | WAV upload; normalised to 16 kHz mono | Key |
| `POST` | `/analyze/video` | Video upload; frames plus audio | Key |
| `WS` | `/ws/stream` | Live call; binary audio and video frames | Key |
| `GET` | `/mock/scenarios` | Lists the frozen contract examples | Key |
| `GET` | `/mock/payload/{name}` | One example payload; loads no models | Key |
| `POST` | `/mock/emit/{name}` | Sends a chosen example to the LLM endpoint | Key |
| `GET` | `/health` | Model status, for platform probes | Public |
| `GET` | `/` | Browser front end | Public |

The key goes in an `X-API-Key` header, or as `?api_key=` for the WebSocket,
since browsers cannot set headers on a WebSocket handshake.

**`/mock/*` exists so the LLM team can build against realistic payloads without
running any models.** The examples are generated by the real fusion engine, so
they cannot drift from what the API actually emits.

---

## Layout

```text
api.py                      FastAPI entry point, auth, health, static frontend
requirements.lock           Pinned dependencies (install this one)
Dockerfile                  Full-mode image with all five models baked in
cloudbuild.yaml             Google Cloud Build pipeline
.github/workflows/          GitHub Actions build, pushes to GHCR

contract/
  CONTRACT.md               The JSON contract the LLM stage consumes
  payloads/                 Nine frozen examples, served by /mock

frontend/                   Vanilla JS UI: capture, upload, WebSocket client
  app.js                      all four modes, plus the live wire protocol
  pcm-worklet.js              16 kHz PCM capture off the audio thread

routers/                    One module per endpoint group
schemas/emotion.py          Pydantic response models

src/
  core/                     Config, model registry, SpeechBrain compatibility
  faceexpression/           MediaPipe blendshape analysis
  ser/                      SpeechBrain speech emotion
  text_emotion/             RoBERTa
  video/ingest.py           ffmpeg wrapper: validation, frames, 16 kHz audio
  streaming/                Turn detection, live sessions, fusion, contract

scripts/
  download_models.py        One-time model fetch
  verify_image.sh           Proves a built image is self-contained
  generate_contract_payloads.py
  check_memory.py

tests/                      Regression and integration tests; most need no models
```

---

## Tests

```bash
pytest -q
```

Most tests need no models. Several enforce
architecture rules rather than behaviour, so breaking one fails the build:

- no module outside `config.py` may read environment variables
- the speech-emotion reliability formula must exist in exactly one place
- the silence threshold must be shared between the upload and live paths
- the SpeechBrain compatibility patches must exist in exactly one place

Those exist because duplication has already caused real failures here.

---

## Container

The image carries all five models, so a cold start never depends on the network:

```bash
docker build -t emotion-detection .
docker run -p 8000:8000 -e PORT=8000 -e API_KEYS=your-key emotion-detection
```

CI builds and pushes it, then verifies the result by running it with
**no network access at all** and asserting every model loads
(`scripts/verify_image.sh`). This matters because the system degrades silently:
the model registry catches every loading exception and `/health` reports success
regardless, so an instance missing a model starts cleanly, passes its health
check, and returns `neutral` forever.

### Deployment requirements

| Requirement | Value | Why |
|---|---|---|
| Memory | 4 GB minimum | 1.54 GB resident; 2 GB tiers do not fit |
| Architecture | `linux/amd64` | Current image is x86-64 |
| HTTPS | Required | Browsers expose camera and microphone only in a secure context; over plain HTTP the voice, video and live-call modes do not work |
| Instances | One | Session state and the call counter are per-process |
| Request timeout | Raise from default | Platform timeouts apply to WebSockets and would cut a live call short |

---

## Further reading

| Document | Contents |
|---|---|
| `contract/CONTRACT.md` | The JSON contract, field by field, with consumer guidance |
| `docs/Technical-Reference.pdf` | Models, architecture and infrastructure, for sharing (built from `docs/TECHNICAL_REFERENCE.md` by `scripts/build_technical_reference.py`) |
| `docs/MODEL_ACCURACY_REVIEW.md` | Current model audit, accuracy measurements, limitations and evaluation commands |
| `BACKLOG.md` | Outstanding engineering work, ordered by priority |
| `deploy/README.md` | Deployment runbook |

---

## Authors

Developed by **Ahmad Shazy**. Final Year Project in multimodal
human-computer interaction.
