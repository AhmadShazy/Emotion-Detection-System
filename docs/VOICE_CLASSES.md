# Voice classes and the sarcasm pattern (flaw #7)

18 December 2026. FYP 2 Phase 3. Measured on Shazy's laptop with
`scripts/measure_voice_classes.py` on the cached CREMA-D features
(`data/colab_crema_full`). Only the **validation** actors (15 actors, 1,224
clips) and the **fusion_train** actors (12 actors, 984 clips) were loaded. The
locked test actors were not opened (`test_split_loaded: false`). The full
report is `Desktop\EDS-eval-out\voice_classes.json` on the laptop.

## The problem

- The voice-only reading comes from SpeechBrain's IEMOCAP model, which knows 4
  emotions: happy, angry, neutral and sad. A frightened or disgusted voice can
  only come out as one of those four.
- Conflict detection only knew 4 face-vs-voice pairs. Text was ignored, so
  positive words said in an angry voice with no camera ("fine, really")
  were never flagged.

## What was possible without changing the JSON

| Gap | Possible? | Why |
|---|---|---|
| Voice fear and disgust | Yes | The `fear` and `disgust` keys already exist in `emotion_probabilities`. The CREMA-D voice head reads the same wav2vec2 embedding and knows 6 classes. |
| Voice or face-head "surprised" | No | No surprised speech or surprised-face labels in the laptop's data (CREMA-D has 6 classes). |
| Sarcasm | Only as a new `conflict_analysis.type` **value** | Keys, nesting and types stay the same. The LLM side has to accept one more string. |

## Part 1: six voice classes

Candidates (all in `src/core/voice_classes.py`):

- **blend w**: w x SpeechBrain + (1 - w) x head
- **graft k**: SpeechBrain keeps its 4-way split. The head's fear + disgust mass
  (times k, capped at 0.9) is added on top.

The rule, fixed before the run, was protocol v2 from the locked test
(`training/final_candidate.py`): at most 1 point less accuracy, macro F1 not
lower, sad F1 not lower, sad recall at most 5 points lower, other F1 at most
0.05 lower, plus the precision guard. The winner is the passing candidate with
the best macro F1 on validation. It must pass v2 again on fusion_train before
it is served.

| Reading | Split | Accuracy | Macro F1 | Angry | Disgust | Fear | Happy | Neutral | Sad | v2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SpeechBrain (served) | validation | 59.42% | 0.304 | 0.89 | 0.00 | 0.00 | 0.16 | 0.75 | 0.39 | (reference) |
| Voice head alone | validation | 65.92% | 0.489 | 0.79 | 0.26 | 0.50 | 0.44 | 0.77 | 0.25 | fails (sad) |
| **graft 1.0** | validation | 62.22% | 0.435 | 0.87 | 0.21 | 0.46 | 0.12 | 0.72 | 0.36 | **passes** |
| SpeechBrain (served) | fusion_train | 63.11% | 0.309 | 0.91 | 0.00 | 0.00 | 0.12 | 0.78 | 0.51 | (reference) |
| Voice head alone | fusion_train | 65.22% | 0.460 | 0.78 | 0.27 | 0.50 | 0.21 | 0.74 | 0.43 | fails (sad) |
| **graft 1.0** | fusion_train | 64.00% | 0.420 | 0.86 | 0.22 | 0.47 | 0.07 | 0.72 | 0.46 | **fails** |

Per-emotion columns are recall. Passing on validation: blend 0.5, 0.6, 0.8 and
0.9, plus graft 0.5 and 1.0. Every one except graft 1.0 is within 0.005 macro F1
of SpeechBrain, because they barely change any label.

**graft 1.0 on fusion_train** misses v2 on happy F1 (0.123 vs 0.189, more than
the 0.05 allowance by 0.016) and on sad recall (by 0.004). Actor bootstrap,
graft 1.0 minus SpeechBrain, 2,000 resamples:

| Split | Macro F1 | Accuracy | Sad recall |
|---|---|---|---|
| validation | +0.129 (+0.091 to +0.159) | +2.8 pts (-0.9 to +5.9) | -3.0 pts (-7.0 to 0.0) |
| fusion_train | +0.109 (+0.071 to +0.139) | +0.9 pts (-2.5 to +3.7) | -5.4 pts (-14.0 to 0.0) |

**Decision under the rule: not served by default.** `VOICE_CLASSES` stays
`speechbrain`. Setting `VOICE_CLASSES=graft` with `VOICE_CLASS_WEIGHT=1.0`
turns it on with no code change. That would be a documented trade-off: fear and
disgust found about half and a fifth of the time, against a lower happy recall.
Whether to accept it is Shazy's call.

Only turns **without a face** are affected. A turn with a face uses the learned
voice+face head, which already has 6 classes.

## Part 2: the `possible_sarcasm` pattern

Rule (`EmotionStateManager.detect_conflict`): the voice reads angry and the
happy family holds at least `SARCASM_TEXT_SHARE` (0.5) of the text model's
mass. It is checked only when no face-vs-voice pattern matched, and it is
detection only: it reweights nothing.

No sarcasm-labelled speech is available, so this checks how often it fires
(false alarms), not whether it is right. On CREMA-D (scripted, mostly neutral
sentences):

| Split | Clips | Fired | Rate | Human voice label when fired |
|---|---:|---:|---:|---|
| validation | 1,224 | 22 | 1.8% | angry 14, no majority 3, neutral 2, sad 1, disgust 1, happy 1 |
| fusion_train | 984 | 13 | 1.3% | angry 8, neutral 4, no majority 1 |

It fired only on "I would like a new alarm clock", the one sentence RoBERTa
reads as positive (desire). In about two thirds of those clips, humans heard
the voice as angry, so the mismatch the flag names was really there. That shows
the pattern is detected correctly. It does not show the speaker meant sarcasm.
`SARCASM_TEXT_SHARE` is hand-set.

## Limits

- CREMA-D is acted speech with set sentences, not microphone input.
- The sarcasm numbers are a false-alarm check on one positive sentence, not an
  accuracy score.
