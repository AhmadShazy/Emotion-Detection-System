# Final locked-test results — Ahmad Sheraz

13 December 2026. This is the one-time score on the 1,229 CREMA-D clips from the
15 test actors that no earlier experiment had opened. The candidate was frozen
before scoring (`data/crema_final_candidate/frozen.json`, SHA256
`f613f8fdc99e327c7fa12bd507ffbd4ee124cbe13e00048c70837a1632d243d9`), and a lock
file now prevents a second score. Full numbers, every prediction and actor
bootstrap intervals are in `evaluation/crema_final_test.json`.

**Update, 13 December:** Shazy approved the recommendation. The face head and
the learned voice+face fusion are now served (see "How they are served" below).
The voice-only label stays on SpeechBrain.

## What changed before the test

**Acceptance rule (protocol v2).** The old screen required a candidate's
sadness precision never to fall below the original model's. For the original
face rules that precision was 1/1 = 100% (one sad prediction among 3,767
training clips), so the target had a denominator of one. The old screen also
protected per-class recall only, which rewarded the face rules for labelling
most clips neutral. v2 (in `training/final_candidate.py`) requires, against
the current model on the same clips:

| Check | Limit |
|---|---|
| Accuracy | at most 1 point lower |
| Macro F1 | not lower |
| Sadness F1 | not lower |
| Sadness recall | at most 5 points lower |
| F1 of each other emotion | at most 0.05 lower |
| Precision of each emotion | at most 5 points lower, checked only where the current model made at least 30 predictions of that emotion |

v2 was written after the earlier training-fold and validation results had been
seen, so it is a post-hoc revision. It was fixed in code and committed before
the test clips were scored. The v1 results stay in the earlier reports.

**Voice sadness fix attempt.** The search added a declared "sad offset" (a
constant added to the sad score before choosing a label, 0 to 1.5) on top of
the nine earlier settings. Choices used training actors only. On training
folds, the selected voice setting passed v2 with offset 0, but on validation it
still recovered fewer sad clips than the current model (25.4% vs 38.8%). It
was not retuned on validation, because that would make the validation score
meaningless.

**Test features.** The test clips were downloaded, checksum-verified and
extracted on this PC's CPU with the unchanged extractor. The face rules, fusion
rules and voice-state builder had changed since the Colab extraction, so the
current-model labels on the test set reflect today's serving rules. A
30-clip validation re-extraction (`evaluation/crema_feature_equivalence.json`)
found identical voice embeddings, the same faces found, a maximum face-feature
difference of 0.02 (GPU vs CPU), and 1/30 face and 2/30 fusion candidate labels
flipping. Expect a few percent of noise on borderline clips from that.

## Results on the locked test

"Current" is what the app serves today. "Candidate" is the frozen model.
Accuracy and macro F1 use clips with one majority human label.

| Component | Clips | Current accuracy | Candidate accuracy | Current macro F1 | Candidate macro F1 | Passes v2 |
|---|---:|---:|---:|---:|---:|---|
| Voice | 1,118 | 57.87% | 62.79% | 0.2805 | 0.4561 | **No** |
| Face | 1,153 | 36.43% | 59.58% | 0.1808 | 0.5690 | Yes |
| Voice + face fusion | 1,170 | 38.38% | 65.98% | 0.2432 | 0.6156 | Yes |

### Recall of each emotion (fraction of real examples found)

| Component | Angry | Disgust | Fear | Happy | Neutral | Sad |
|---|---:|---:|---:|---:|---:|---:|
| Voice current | 89.3% | 0.0% | 0.0% | 7.5% | 77.8% | 33.3% |
| Voice candidate | 78.7% | 30.9% | 42.1% | 30.2% | 75.0% | 21.1% |
| Face current | 2.4% | 0.0% | 0.0% | 54.8% | 92.0% | 0.0% |
| Face candidate | 65.4% | 68.4% | 29.4% | 86.6% | 47.8% | 54.0% |
| Fusion current | 93.4% | 0.0% | 0.0% | 3.4% | 84.6% | 31.2% |
| Fusion candidate | 78.3% | 75.6% | 30.1% | 92.7% | 64.6% | 34.4% |

The face model's neutral recall drop is expected. The current face rules call
most clips neutral (neutral precision 33.9%); the candidate's neutral
predictions are right 73.8% of the time.

### Uncertainty (candidate minus current, 5,000 resamples of the 15 test actors)

| Component | Macro F1 change (95% interval) | Accuracy change | Sad recall change |
|---|---|---|---|
| Voice | +0.174 (+0.128 to +0.215) | +5.0 pts (+1.3 to +8.9) | −13.0 pts (−36.4 to +8.5) |
| Face | +0.387 (+0.325 to +0.444) | +23.2 pts (+16.9 to +29.2) | +54.3 pts (+43.4 to +66.1) |
| Fusion | +0.372 (+0.308 to +0.428) | +27.7 pts (+19.5 to +34.5) | +2.9 pts (−12.3 to +17.3) |

## Recommendation

1. **Face: promote the candidate.** It passes every v2 check, and the gains are
   far outside the actor-resampling uncertainty. For the first time, face
   detects sadness, disgust and fear.
2. **Voice + face fusion: promote the candidate.** It passes v2 and is the most
   accurate component. It needs the new voice head's probabilities as an input,
   even if the voice label itself stays on the current model.
3. **Voice on its own: keep the current model for now.** The candidate is better
   overall and finds disgust, fear and happiness, which today's 4-class voice
   model cannot. But it fails the sadness rule (21.1% vs 33.3% recall, F1 also
   lower). The interval on that drop includes zero, so the regression is not
   certain, but the rule says no. Accepting it would be a documented trade-off,
   and that is Shazy's decision.

## Limits

- CREMA-D is acted English speech with set sentences. These numbers do not
  show accuracy on natural microphone or webcam input.
- The candidates have six classes and never output "surprised". The current
  face rules can output it. Text emotion and the three-way text/voice/face
  fusion that serving uses are not measured here.

## How they are served

- The heads live in `src/core/models/crema_heads_v1.json` (plain arrays, no
  pickle) and are run by `src/core/crema_heads.py` in numpy. The file holds
  the frozen candidate unchanged; `tests/test_crema_heads.py` checks its hash
  and re-makes all 1,153 face and fusion test decisions with the served code.
- The feature extractors did not change: MediaPipe FaceLandmarker and the
  SpeechBrain wav2vec2 IEMOCAP model. SpeechBrain now also returns its
  768-value embedding; its label and confidence are unchanged (tested against
  `classify_batch`).
- **Face** (video upload and live call): the clip's emotion and confidence
  come from the face head. The blendshape rules still run per frame for the
  timeline and instability. The face can now report disgust and fear, and no
  longer reports surprised.
- **Voice + face**: when both a face and speech are present, one learned
  reading replaces the two separate votes in fusion, carrying their combined
  weight. Text is still fused on top as before. The face/voice conflict label is
  still detected and reported, but no longer reweights the result.
- **Voice only, text only, face only**: voice keeps the SpeechBrain label;
  text is unchanged; face-only uses the face head.
- `USE_LEARNED_HEADS=false` restores the earlier rules with no code change.
- The live call samples faces at about 3 fps, while training used 5 fps. The
  head reads averages over the turn, so this should matter little, but it is
  untested on labelled live footage.
