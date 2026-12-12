# Colab pilot results — Ahmad Sheraz

Training export: 2 October 2026. Independently checked locally: 4 October 2026.

The Colab run succeeded. It trained three small emotion classifiers using
features from the existing pretrained models. The large speech encoder and
MediaPipe were frozen; this was not end-to-end fine-tuning. The resulting
classifiers are experimental and have not replaced the application's models.

## What the ZIP contains

- **912 feature records:** numerical summaries of public voice/video clips.
- **Three classifiers:** voice, face and combined audio/video prediction.
- **180 validation predictions:** the answers produced on actors not used to
  fit the classifiers, alongside human labels and evaluation results.
- **Dataset and environment records:** clip identifiers, actor partitions,
  source/model checksums, software versions and the dataset license.

The original ZIP and all its contents are preserved under
`data/colab_crema_pilot/`, which is ignored by Git. No private recordings were
needed for this experiment. The original notebook is
[saved in Colab](https://colab.research.google.com/drive/11nPpYevv2X1oiIDglwf1Tj9C_RRg21vy).

## Measured results

Accuracy means the fraction of correct predictions. Macro F1 also considers
false alarms and missed emotions, giving each emotion equal importance. A
high overall accuracy can hide a model that mostly predicts the common neutral
class, so both measures matter.

| Task | Clear-label examples | Existing accuracy | Trained accuracy | Existing macro F1 | Trained macro F1 |
|---|---:|---:|---:|---:|---:|
| Voice emotion | 165 | 60.61% | 62.42% | 0.3197 | 0.4807 |
| Facial expression | 167 | 37.13% | 47.90% | 0.2105 | 0.4569 |
| Audio/video fusion | 168 | 42.86% | 60.71% | 0.2633 | 0.5674 |

Each task starts with the same 180 clips from 15 validation actors. Human
raters sometimes tied between emotions; the clear-label metrics omit those
ties. The different denominators above are intentional because voice, face
and audiovisual perception have separate reference labels. The full report
also evaluates ties using membership in the set of reference emotions.

The existing voice classifier cannot output fear or disgust; the candidate
can. Part of the macro F1 gain comes from extending class coverage. All results
use the same six-class target task. CREMA-D does not contain surprise.

## Why the models are not ready for automatic replacement

The overall gains hide several regressions:

| Task / emotion | Correct before | Correct after | Recall before → after |
|---|---:|---:|---:|
| Voice / sadness | 6 of 11 | 2 of 11 | 54.55% → 18.18% |
| Voice / neutral | 69 of 91 | 61 of 91 | 75.82% → 67.03% |
| Face / neutral | 41 of 56 | 26 of 56 | 73.21% → 46.43% |
| Fusion / neutral | 43 of 54 | 33 of 54 | 79.63% → 61.11% |
| Fusion / sadness | 7 of 21 | 6 of 21 | 33.33% → 28.57% |

This pilot trained the voice head on only 27 uniquely labeled sad examples,
and the fusion head on only nine. More data is a sensible next experiment,
but improvement is not guaranteed. Class balancing, feature quality and
domain mismatch also affect these errors.

The classifiers' settings were selected using these validation results.
Consequently, these are preliminary development scores, not independent final
test scores or a guarantee for natural conversation.

The [follow-up improvement plan](MODEL_BETTERMENT_PLAN.md) examines where sad
clips were misclassified and describes class-specific selection checks. It
distinguishes verified diagnoses from proposed training experiments.

## Does combining voice and face help?

These comparisons all use the **same audiovisual reference labels**, so they
can be compared directly:

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Existing fusion rules | 42.86% | 0.2633 |
| Trained voice alone | 46.43% | 0.3844 |
| Trained face alone | 53.57% | 0.5151 |
| Equal average of trained voice/face scores | 57.74% | 0.5200 |
| Trained fusion classifier | 60.71% | 0.5674 |

I resampled whole actors 5,000 times, comparing predictions on the same sampled
actors. The descriptive 95% interval for fusion's accuracy gain over the
existing rules is +10.24 to +24.71 percentage points. Against equal averaging
it is -2.94 to +9.36 points, so this pilot does not clearly establish that the
more complex fusion classifier beats averaging. These intervals do not correct
for selecting models on validation and are not an independent significance test.

## Checks performed on the actual export

- The manifest matches the independently downloaded official metadata,
  including all labels and media hashes. Raw JSON hashes differ between local
  and Colab copies because of Windows/Linux line endings; parsed content is equal.
- Source hashes match the feature extractor, face rules, fusion rules, voice
  state builder and trainer used in the project.
- All 912 expected development records are present, finite and correctly
  shaped. There are no final-test feature records in the ZIP.
- The 49 modality-training, 12 fusion-training, 15 validation and 15 final-test
  actors are disjoint.
- The three exported JSON classifiers reproduce every one of the 180 saved
  validation predictions. All nine sets of reported metrics reproduce exactly.
- Import rejects unsafe archive paths and unexpected files; feature arrays
  load with pickle disabled. The original export remains unchanged.

Evidence: [full predictions and scores](evaluation/crema_pilot_validation.json),
[independent audit and uncertainty estimates](evaluation/crema_pilot_audit.json),
[actor partitions](evaluation/crema_pilot_split.json).

## Next experiment and promotion checks

The [full-data Colab notebook](https://colab.research.google.com/drive/1qG2L5fqOonB_hYKfzlIoU05R24NYYiJD)
uses all development recordings from the same actor partitions, rather than
12 clips per actor. It retains the same features, six-class targets, classifier
family and four-value regularization search. It downloads no final-test media.
Its result archive is named `emotion_accuracy_full_results.zip`.
The run has started on a free T4; full-data results are still pending. A local
[copy of that notebook](../notebooks/Emotion_Accuracy_Full_Data.ipynb) and the
[continuation checkpoint](ACCURACY_PROGRESS.md) preserve the next steps.

After that run, check whether the additional data improves sadness/neutral
recall while retaining the broader class coverage. Compare against both the
original models and simple averaging. Freeze the chosen approach before
evaluating the reserved actors once. Check missing modalities, score
calibration, CPU processing time and the API contract before integration.

The application remains unchanged by the training experiment until those
checks support a specific replacement. No target accuracy percentage has
been promised or established for the full multimodal system.

## Other model work

The earlier [text mapping correction](MODEL_ACCURACY_REVIEW.md) remains a
separate result: top-1 core label membership rose from 66.41% to 71.73% on
5,427 official GoEmotions test examples, without retraining the text model.

The [transcription comparison](PUBLIC_DATA_TRAINING.md#separate-speech-to-text-comparison)
measured three installed/cached decoders on 30 public scripted clips. Larger
models reduced word errors but increased CPU time; no live default was changed.

Text-plus-voice-plus-face fusion, surprise detection and natural English
conversation still need appropriate labeled evaluation. Public datasets let us
start now. Later, independently labeled recordings from the actual microphone,
camera and intended speakers will assess real usage conditions.

## Complete implementation

- [Archive audit and metric reproduction](../training/audit.py)
- [Training and export](../training/fit.py)
- [Pipeline regression checks](../tests/test_training_pipeline.py)
- [Dataset preparation and workflow](PUBLIC_DATA_TRAINING.md)
