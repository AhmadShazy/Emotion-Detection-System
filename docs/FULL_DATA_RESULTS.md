# Full-data Colab results — Ahmad Sheraz

6 October 2026. These are development-validation results, not final-test or live-use accuracy.

## Import and audit

The complete export passed the audit: 6,213 development feature records, 1,224 validation predictions, and three exported classifiers. All source signatures match; every saved prediction and metric was reproduced. No final-test feature files were included. The original archive and extracted experiment are preserved in `data/colab_crema_full/`.

Archive SHA256: `4907cd312e626d38c030bbef1fa561e538ad15c61565a821988af97f0d678174`.

## Performance on the same validation examples

| Component | Original accuracy | Candidate accuracy | Original macro F1 | Candidate macro F1 |
|---|---:|---:|---:|---:|
| Voice | 59.42% | 58.61% | 0.3044 | 0.4667 |
| Face | 36.34% | 57.12% | 0.2050 | 0.5306 |
| Fusion | 41.71% | 57.85% | 0.2500 | 0.5604 |

Accuracy uses clips with one majority label: 1,109 voice, 1,131 face, and 1,146 AV examples. Tied references remain in separate set-valued accuracy. Macro F1 gives the six emotions equal importance. Original baselines cannot predict all six classes, which partly explains the coverage gains.

Face improved substantially. Voice gained broader class coverage but slightly lost overall accuracy. Learned fusion improved over the original rules; equal averaging scored 61.69% accuracy and 0.5717 macro F1, compared with the learned fusion's 57.85% and 0.5604. Equal averaging still has lower sadness recall, so its aggregate score is not sufficient to choose it.

## Sadness and neutral remain concerns

| Component | Original sad recall | Candidate sad recall | Original neutral recall | Candidate neutral recall |
|---|---:|---:|---:|---:|
| Voice | 38.81% | 28.36% | 75.31% | 62.03% |
| Face | 0.00% | 23.88% | 71.12% | 60.22% |
| Fusion | 27.36% | 37.74% | 78.57% | 48.90% |

Voice recovered 19 of 67 sad clips, compared with the original 26. Learned AV fusion recovered 40 of 106 sad clips, compared with the original 29; equal averaging recovered 27. The complete confusion matrices and per-class precision/recall/F1 are saved in `docs/evaluation/crema_full_per_class.json`.

## Every emotion

### Voice

| Emotion | Support | Original precision | Candidate precision | Original recall | Candidate recall | Original F1 | Candidate F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| angry | 159 | 44.90% | 64.58% | 88.68% | 77.99% | 0.5962 | 0.7066 |
| disgust | 81 | 0.00% | 21.64% | 0.00% | 35.80% | 0.0000 | 0.2698 |
| fear | 98 | 0.00% | 45.54% | 0.00% | 52.04% | 0.0000 | 0.4857 |
| happy | 64 | 40.00% | 38.96% | 15.62% | 46.88% | 0.2247 | 0.4255 |
| neutral | 640 | 77.49% | 85.38% | 75.31% | 62.03% | 0.7639 | 0.7186 |
| sad | 67 | 17.57% | 14.73% | 38.81% | 28.36% | 0.2419 | 0.1939 |

### Face

| Emotion | Support | Original precision | Candidate precision | Original recall | Candidate recall | Original F1 | Candidate F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| angry | 174 | 16.67% | 57.58% | 17.82% | 65.52% | 0.1722 | 0.6129 |
| disgust | 139 | 0.00% | 55.77% | 0.00% | 41.73% | 0.0000 | 0.4774 |
| fear | 122 | 0.00% | 44.78% | 0.00% | 49.18% | 0.0000 | 0.4688 |
| happy | 195 | 55.09% | 67.65% | 61.03% | 82.56% | 0.5791 | 0.7436 |
| neutral | 367 | 36.05% | 71.75% | 71.12% | 60.22% | 0.4785 | 0.6548 |
| sad | 134 | 0.00% | 21.48% | 0.00% | 23.88% | 0.0000 | 0.2261 |

### Fusion

| Emotion | Support | Original precision | Candidate precision | Original recall | Candidate recall | Original F1 | Candidate F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| angry | 176 | 44.02% | 65.57% | 85.80% | 78.98% | 0.5819 | 0.7165 |
| disgust | 151 | 0.00% | 64.18% | 0.00% | 56.95% | 0.0000 | 0.6035 |
| fear | 168 | 0.00% | 64.29% | 0.00% | 37.50% | 0.0000 | 0.4737 |
| happy | 181 | 42.86% | 63.05% | 6.63% | 86.74% | 0.1148 | 0.7302 |
| neutral | 364 | 46.20% | 70.36% | 78.57% | 48.90% | 0.5819 | 0.5770 |
| sad | 106 | 18.59% | 20.00% | 27.36% | 37.74% | 0.2214 | 0.2614 |

## Interpretation and next experiment

Actor-level paired bootstrap intervals support the face and fusion gains over their original baselines on this validation set. Voice accuracy differences remain uncertain. Learned fusion does not establish a reliable advantage over equal averaging or face alone. These descriptive intervals do not correct for model selection on validation.

The subsequent run followed `docs/REGRESSION_FOLLOWUP_PLAN.md`: a small, declared class-weight/regularization comparison with actor-grouped cross-validation inside training partitions. It is now complete; see [follow-up results](REGRESSION_FOLLOWUP_RESULTS.md). It preserves this imported experiment and reports individual emotions before considering replacement. No serving model has been activated, and the 1,229 reserved test clips remain unevaluated.

CREMA-D does not establish text-emotion accuracy, surprise detection, realistic conversational transfer, or three-way text/voice/face fusion accuracy. Those still require appropriate separate benchmarks.
