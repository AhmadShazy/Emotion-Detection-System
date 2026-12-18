# Upload transcription speed (FYP 2 Phase 4, flaw #16)

## Problem
Uploads (`/analyze/voice`, `/analyze/video`) transcribe with openai-whisper
`base` behind one global lock (`_WHISPER_LOCK` in `src/interactive_modes.py`),
so uploads are transcribed one at a time. The flaw list suggested removing
the lock. **The lock stays**: the comment above it documents that two decodes
on the shared model write into each other's cache and can mix two users'
transcripts, with no error. So the safe lever is how long one transcription
takes.

Already ruled out earlier: faster-whisper `base` int8 for uploads
(8.1% word error rate vs 2.3%, `docs/evaluation/asr_validation.json`).

## Method
`scripts/measure_upload_speed.py`, the same 30 CREMA-D **validation** clips
and the same word-error code as `training/asr.py` (Whisper English
normaliser, 173 reference words). openai-whisper `base`, float32, CPU,
4 threads, Shazy's laptop (i7-6600U), 18 Dec 2026. The locked test set was
not loaded.

Rule fixed **before** measuring: a smaller beam replaces beam 5 only if
word error rate rises by at most 1.0 percentage point **and** the median time
per clip drops by at least 25%.

## Results

| Beam | Word errors | WER | Median s | p95 s | Transcripts changed vs beam 5 |
|---|---|---|---|---|---|
| 5 (old) | 4 | 2.31% | 2.97 | 6.13 | 0 |
| 2 | 3 | 1.73% | 2.86 | 3.71 | 4 |
| 1 | 5 | 2.89% | 2.20 | 2.36 | 6 |

- Beam 2: more accurate, but only 3.6% faster, so it fails the speed rule.
- Beam 1: +0.58 points WER (one extra word wrong), 26.0% faster median, and
  the slow tail (p95) falls from 6.13 s to 2.36 s. Passes both rules.

## Decision
Uploads use `UPLOAD_ASR_BEAM_SIZE=1` (new setting in `src/core/config.py`).
The live call keeps `ASR_BEAM_SIZE=5` (faster-whisper tiny, not measured
here, unchanged).

Honest limits: the speed gain clears the bar only just (26.0% vs 25%), and
the WER difference is one word on a small scripted set. Set
`UPLOAD_ASR_BEAM_SIZE=5` to restore the old behaviour without a code change.

## Effect on the payload
No key, nesting or type changes. On uploads the transcript text
(`user_input`) can differ slightly from before (6 of 30 clips here), and with
it the text emotion reading for those turns.
