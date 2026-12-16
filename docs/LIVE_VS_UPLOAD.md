# Live call vs upload: what matches and what differs

Flaw #10 (FYP 2 Phase 3). The same speech and face should get the same answer
whether it arrives as an uploaded file (`/analyze/voice`, `/analyze/video`) or
through a live call (`/ws/stream`). Every setting below lives in
`src/core/config.py` and can be changed in `.env`.

| What | Upload | Live | Same? | Setting |
|---|---|---|---|---|
| Voice emotion (SpeechBrain) audio window | last 6 s | last 6 s | **Yes (new)** | `SER_MAX_SECONDS` |
| Face frames per second | 5 | 3 | No, on purpose (speed) | `UPLOAD_VIDEO_FPS`, `LIVE_VIDEO_FPS` |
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

## Why two settings still differ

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

**Face frame rate.** The face head was trained on 5 fps features, so uploads
stay at 5. Live stays at 3 to keep turns fast. The head uses the mean and
spread of blendshapes across the turn, which change little with the sampling
rate. `scripts/measure_live_upload_drift.py` measures, on CREMA-D validation
clips, how often 3 fps and 5 fps give the same clip label, the accuracy of
each, and MediaPipe time per frame. Results go to
`docs/evaluation/live_upload_drift.json`.

## How to re-measure

```
python -m scripts.measure_live_upload_drift --root data/crema_full --limit 60 --asr
```

Needs the cached models and CREMA-D validation video. Never uses the locked
test actors.
