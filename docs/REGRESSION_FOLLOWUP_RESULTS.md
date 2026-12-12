# Regression follow-up results — Ahmad Sheraz

6 October 2026. Development validation only; final-test actors remain locked.

The full Colab experiment is preserved. This follow-up changed only the small classification layers over its saved features. Settings were selected on actor-grouped training folds, then scored on the same 1,224 validation clips. The research screen is provisional; all class losses are reported below.

## Measured comparison

| Component / experiment | Accuracy | Macro F1 | Sad recall | Sad precision | Neutral recall |
|---|---:|---:|---:|---:|---:|
| Voice / Original | 59.42% | 0.3044 | 38.81% | 17.57% | 75.31% |
| Voice / Colab full | 58.61% | 0.4667 | 28.36% | 14.73% | 62.03% |
| Voice / Follow-up | 65.92% | 0.4889 | 25.37% | 19.32% | 76.72% |
| Face / Original | 36.34% | 0.2050 | 0.00% | 0.00% | 71.12% |
| Face / Colab full | 57.12% | 0.5306 | 23.88% | 21.48% | 60.22% |
| Face / Follow-up | 59.68% | 0.5135 | 8.96% | 16.44% | 79.29% |
| Fusion / Original | 41.71% | 0.2500 | 27.36% | 18.59% | 78.57% |
| Fusion / Colab full | 57.85% | 0.5604 | 37.74% | 20.00% | 48.90% |
| Fusion / Follow-up | 62.22% | 0.5813 | 28.30% | 21.74% | 67.58% |

Accuracy uses unique-majority references: 1,109 voice, 1,131 face and 1,146 AV clips. Macro F1 gives each of the six emotions equal weight. Recall is the fraction of actual examples of an emotion recovered; precision is the fraction of predictions of that emotion that were correct.

## Selection and regression checks

- Voice: {'C': 0.1, 'weighting': 'sqrt_balanced_sad_1.5'}; training-fold selection `research_fallback_not_approved`. Validation screen failed. Shortfalls beyond allowed tolerances: angry_recall: 5.06%, sad_recall: 13.43%.
- Face: {'C': 0.01, 'weighting': 'none'}; training-fold selection `research_fallback_not_approved`. Validation screen passed. Shortfalls beyond allowed tolerances: none.
- Fusion: {'C': 0.01, 'weighting': 'sqrt_balanced_sad_1.5'}; training-fold selection `research_fallback_not_approved`. Validation screen failed. Shortfalls beyond allowed tolerances: angry_recall: 2.39%, neutral_recall: 5.99%.

A research fallback is the smallest worst shortfall among the declared trials, not an approved replacement. A validation pass alone also cannot authorize promotion if training-fold checks failed or independent test evidence is absent.

Subsequent review found a limitation in this provisional rule: the original face model's training sadness precision is 100% based on just one correct prediction (1/436 sad examples recovered). That one-example precision must not become a production requirement, and it distorts the fallback ranking. The measured predictions remain valid. See the training-only [nonlinear comparison and protocol diagnosis](NONLINEAR_SCREEN_RESULTS.md).

## Fusion alternatives on identical AV labels

| Follow-up method | Accuracy | Macro F1 | Sad recall | Neutral recall |
|---|---:|---:|---:|---:|
| fusion_followup | 62.22% | 0.5813 | 28.30% | 67.58% |
| fusion_weighted_average | 62.57% | 0.5500 | 11.32% | 82.69% |
| fusion_equal_average | 64.40% | 0.5657 | 14.15% | 89.56% |
| fusion_voice_only | 51.75% | 0.4343 | 19.81% | 82.97% |
| fusion_face_only | 59.34% | 0.5185 | 7.55% | 75.82% |
| fusion_baseline | 41.71% | 0.2500 | 27.36% | 78.57% |

The weighted average uses voice weight 0.25; that weight was selected on the separate fusion-training actors.

## Every emotion

### Voice

| Emotion | Support | Original recall | Colab recall | Follow-up recall | Follow-up precision | Follow-up F1 |
|---|---:|---:|---:|---:|---:|---:|
| angry | 159 | 88.68% | 77.99% | 78.62% | 63.45% | 0.7022 |
| disgust | 81 | 0.00% | 35.80% | 25.93% | 25.00% | 0.2545 |
| fear | 98 | 0.00% | 52.04% | 50.00% | 50.52% | 0.5026 |
| happy | 64 | 15.62% | 46.88% | 43.75% | 46.67% | 0.4516 |
| neutral | 640 | 75.31% | 62.03% | 76.72% | 84.22% | 0.8029 |
| sad | 67 | 38.81% | 28.36% | 25.37% | 19.32% | 0.2194 |

### Face

| Emotion | Support | Original recall | Colab recall | Follow-up recall | Follow-up precision | Follow-up F1 |
|---|---:|---:|---:|---:|---:|---:|
| angry | 174 | 17.82% | 65.52% | 60.34% | 58.33% | 0.5932 |
| disgust | 139 | 0.00% | 41.73% | 39.57% | 54.46% | 0.4583 |
| fear | 122 | 0.00% | 49.18% | 36.07% | 60.27% | 0.4513 |
| happy | 195 | 61.03% | 82.56% | 86.15% | 66.67% | 0.7517 |
| neutral | 367 | 71.12% | 60.22% | 79.29% | 64.38% | 0.7106 |
| sad | 134 | 0.00% | 23.88% | 8.96% | 16.44% | 0.1159 |

### Fusion

| Emotion | Support | Original recall | Colab recall | Follow-up recall | Follow-up precision | Follow-up F1 |
|---|---:|---:|---:|---:|---:|---:|
| angry | 176 | 85.80% | 78.98% | 78.41% | 69.00% | 0.7340 |
| disgust | 151 | 0.00% | 56.95% | 53.64% | 72.32% | 0.6160 |
| fear | 168 | 0.00% | 37.50% | 36.90% | 65.26% | 0.4715 |
| happy | 181 | 6.63% | 86.74% | 86.19% | 65.27% | 0.7429 |
| neutral | 364 | 78.57% | 48.90% | 67.58% | 67.96% | 0.6777 |
| sad | 106 | 27.36% | 37.74% | 28.30% | 21.74% | 0.2459 |

## Verification and limits

The independent export check reproduced every saved validation prediction through the complete JSON-only voice/face/fusion chain, all ten metric sets and the original baseline labels. Individual head checks also require identical class decisions on all 6,213 development features; probability tolerances account for float32 scaler rounding. Thirty-five focused pipeline, recovery and selection tests passed.

Paired bootstrap intervals resample the 15 validation actors 5,000 times and are saved in `evaluation/crema_followup_audit.json`. They describe validation sampling uncertainty, not a correction for development/model-selection decisions. The outer validation has already been inspected during earlier work; only the reserved 1,229 clips can provide a fresh final test after the candidate is frozen.

No serving model was changed. CREMA-D does not validate surprise, semantic text emotion, natural conversational transfer, or three-way text/voice/face fusion. Those require separate suitable labels.

[View the accuracy/sadness comparison chart](evaluation/accuracy_sadness_tradeoff.png).
