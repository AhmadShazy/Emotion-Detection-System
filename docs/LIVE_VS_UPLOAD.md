# Live call vs upload: what matches and what differs

Flaw #10 (FYP 2 Phase 3). The same speech and face should get the same answer
whether it arrives as an uploaded file (`/analyze/voice`, `/analyze/video`) or
through a live call (`/ws/stream`). Every setting below lives in
`src/core/config.py` and can be changed in `.env`.

| What | Upload | Live | Same? | Setting |
|---|---|---|---|---|
| Voice emotion (SpeechBrain) audio window | last 6 s | last 6 s | **Yes (new)** | `SER_MAX_SECONDS` |
| Face frames per second | 5 | 5 | **Yes (since 2026-12-17; was 3)** | `UPLOAD_VIDEO_FPS`, `LIVE_VIDEO_FPS` |
| Speech-to-text model | openai-whisper base | faster-whisper tiny (int8) | No, on purpose (speed) | `UPLOAD_ASR_MODEL`, `LIVE_ASR_MODEL` |
| Face smoothing window | 2 s | 2 s | Yes (already) | `SMOOTHING_SECONDS` (mediapipe_analyzer.py) |
| Silence threshold, hallucination filter, text threshold, fusion, payload | shared code | shared code | Yes (already) | — |

## What changed

1. **Voice window is now shared.** Uploads used to send the whole file (up to
   30 s of video) to the voice model while live calls sent only the last 6 s.
   Both now call `src/ser/ser_engine.clip_to_tail` with `SER_MAX_SECONDS`.
   `tests/test_live_upload_alignment.py` feeds one recording through both paths
   and checks the voice model receives exactly the same samples.
   Clips of 6 s or less are not affected at all, so the CREMA-D accuracy numbers
   (clips of about 2 to 3 s) cannot move. Uploads longer than 6 s get faster.
2. **No hidden constants.** `FRAME_SAMPLE_FPS` (ingest.py) and
   `SER_MAX_SECONDS` (call_session.py) were hard-coded; they now come from
   config, and a test fails if any module sets them to a literal again. The
   ASR sizes ("base", "tiny") used by the server and by
   `scripts/download_models.py` also come from config.
3. **Live frame buffer bug.** The live buffer was a fixed 90 frames, which only
   meant "30 seconds" at 3 fps. It is now `30 s x LIVE_VIDEO_FPS`, so raising
   the live rate no longer shortens the window silently.

## Why one setting still differs

**Speech-to-text.** Measured on 30 CREMA-D validation sentences, 4 CPU threads
(`docs/evaluation/asr_validation.json`):

| Model | Word error rate | Median time per clip |
|---|---|---|
| faster-whisper tiny int8 (live) | 11.6% | 1.11 s |
| faster-whisper base int8 | 8.1% | 3.08 s |
| openai-whisper base float32 (upload) | 2.3% | 4.59 s |

Running base live would make each turn wait about three times longer, so live
keeps tiny. Text-emotion accuracy (GoEmotions) is measured on typed text, not
on ASR output, so this choice does not change the 72.2% figure.

**Face frame rate (now the same).** The face head was trained on 5 fps
features. Live used 3 fps for speed until the check below; Shazy chose to
match uploads at 5 fps on 2026-12-17. The head uses the mean and
spread of blendshapes across the turn, which change little with the sampling
rate. `scripts/measure_live_upload_drift.py` measures, on CREMA-D validation
clips, how often 3 fps and 5 fps give the same clip label, the accuracy of
each, and MediaPipe time per frame. Results go to
`docs/evaluation/live_upload_drift.json`.

## Measured on the development laptop (2026-12-16)

Intel i7-6600U, 2 cores / 4 threads, `scripts/measure_live_upload_drift.py`.
Median seconds per call.

Voice-emotion model (SpeechBrain), whole clip vs last 6 s:

| Audio length | Whole clip (old upload) | Last 6 s (now both) |
|---|---|---|
| 3 s | 1.06 | 1.07 |
| 6 s | 1.99 | 1.98 |
| 10 s | 3.25 | 1.91 |
| 20 s | 6.59 | 1.95 |
| 30 s | 9.91 | 2.08 |

Speech-to-text:

| Audio length | Live (faster-whisper tiny int8) | Upload (openai-whisper base) |
|---|---|---|
| 3 s | 1.76 | 5.15 |
| 10 s | 1.72 | 12.93 |
| 20 s | 3.05 | 15.49 |

Face 3 fps vs 5 fps, 200 CREMA-D validation clips from 15 actors (measured in
a Linux cloud container, so face timings there are not laptop timings):

| | Live rate (3 fps) | Upload rate (5 fps) |
|---|---|---|
| Same clip label as the other rate | 88% | 88% |
| Accuracy vs human face labels | 53.0% | 57.0% |
| Median face time per clip | 0.08 s | 0.13 s |

The live rate is 4 points lower on these clips. That gap is not proven: it
comes from 24 clips where the two rates disagree, so it could be noise. Also
CREMA-D clips last only 2 to 3 s (about 7 frames at 3 fps), while real live
turns are longer and give the head more frames. Live now uses 5 fps
(`LIVE_VIDEO_FPS=5`), which removes the difference at about two thirds more
face time per turn. Set it back to 3 if a slow machine falls behind.

## How to re-measure

```
python -m scripts.measure_live_upload_drift --root data/crema_full --limit 60 --asr
```

Needs the cached models and CREMA-D validation video. Never uses the locked
test actors.
