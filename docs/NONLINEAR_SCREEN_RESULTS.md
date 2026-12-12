# Nonlinear training-only screen — Ahmad Sheraz

6 October 2026. These scores are actor-grouped cross-validation within training, not the outer validation or final test.

Six declared settings per modality were tested, each with a single 32-unit hidden layer. All settings converged in every fold. None passed every provisional regression check. The outer validation and final-test feature records were not opened, and no serving weights were changed.

## A limitation in the provisional selection rule

The original face rules predicted sadness only once among the 3,767 uniquely labeled training examples, and that one prediction was correct. This produces 100% precision but only 1/436 = 0.23% sadness recall. Requiring new models to match that raw precision is an unreliable acceptance target: its denominator is one. It also distorts the fallback ranking toward conservative models that rarely predict sadness.

The completed runs and their declared screens are preserved, not retrospectively relabeled as successful. Every tested face setting also fails the separate neutral-recall constraint, even if that unreliable sadness-precision condition is ignored. Therefore removing that condition alone would not produce a passing candidate. Future acceptance rules need explicit error costs and adequate support for each precision estimate; do not copy this exploratory rule into production.

## All declared trials

### Voice

| Setting | Accuracy | Macro F1 | Sad recall | Sad precision | Neutral recall | Passes screen |
|---|---:|---:|---:|---:|---:|---|
| Original baseline | 60.17% | 0.2802 | 33.49% | 19.89% | 79.24% | reference |
| alpha=1.0, none | 67.45% | 0.4285 | 13.88% | 29.59% | 88.21% | False |
| alpha=1.0, balanced | 52.08% | 0.4273 | 50.24% | 16.18% | 52.06% | False |
| alpha=1.0, sqrt_balanced_sad_1.5 | 59.44% | 0.4458 | 39.71% | 18.36% | 67.45% | False |
| alpha=10.0, none | 66.93% | 0.2975 | 0.00% | 0.00% | 93.58% | False |
| alpha=10.0, balanced | 46.58% | 0.3855 | 53.59% | 15.18% | 42.71% | False |
| alpha=10.0, sqrt_balanced_sad_1.5 | 63.55% | 0.3739 | 28.23% | 20.49% | 81.02% | False |

### Face

| Setting | Accuracy | Macro F1 | Sad recall | Sad precision | Neutral recall | Passes screen |
|---|---:|---:|---:|---:|---:|---|
| Original baseline | 39.71% | 0.2056 | 0.23% | 100.00% | 94.50% | reference |
| alpha=1.0, none | 58.80% | 0.5486 | 23.39% | 28.90% | 64.63% | False |
| alpha=1.0, balanced | 56.54% | 0.5429 | 28.90% | 27.75% | 51.33% | False |
| alpha=1.0, sqrt_balanced_sad_1.5 | 57.63% | 0.5508 | 30.05% | 28.17% | 57.00% | False |
| alpha=10.0, none | 60.71% | 0.5138 | 7.11% | 39.24% | 84.22% | False |
| alpha=10.0, balanced | 59.41% | 0.5567 | 23.39% | 28.73% | 61.35% | False |
| alpha=10.0, sqrt_balanced_sad_1.5 | 59.76% | 0.5542 | 30.96% | 29.09% | 69.33% | False |

## What to do next

1. Keep the current serving models while retaining all measured candidates. More overall accuracy alone does not resolve the sadness problem.
2. Correct the research selection protocol before another run: report prediction counts and actor uncertainty for precision, and specify practical false-alarm/missed-emotion targets. A one-example precision estimate must not set a hard production requirement. Do not claim success by loosening a rule after viewing validation results.
3. Review confused training clips and their modality-specific human labels. The current experiments reduce each voice clip to a mean embedding and each face clip to mean/standard-deviation blendshape features; they do not train those feature extractors. A next representation experiment can compare temporal features or partial speech-encoder fine-tuning on training actors, with declared choices and saved checkpoints. This is proposed work, not an improvement already measured.
4. Rebuild fusion after modality selection, freeze the complete candidate and acceptance rules, then evaluate the 1,229 reserved test clips once. Follow with CPU timing, missing-modality behavior and API checks before integration.
5. Use separate suitable benchmarks for text, surprise and three-way fusion. Collect independently labeled natural English microphone/camera examples later to measure transfer to the intended setting.

All 12 saved out-of-fold prediction sets and their metrics reproduced exactly. Thirty-eight focused pipeline, recovery and experiment tests passed. This result rejects these specific configurations under the stated provisional screen; it does not prove that the encoders or all nonlinear classifiers have reached their limits.

The weighted neural-classifier interface was checked against the installed library and the official [scikit-learn 1.7 documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.neural_network.MLPClassifier.html).
