# Public-data training workflow

Prepared for Ahmad Sheraz, 2 October 2026.

The completed pilot trained small supervised classifiers over the project's
existing speech and facial features. Its exported models and all validation
predictions have been independently verified; see [the pilot results](COLAB_PILOT_RESULTS.md).
The subsequent full-development export is also audited: all 6,213 feature files,
1,224 validation predictions and three heads passed verification. See
[full-data results](FULL_DATA_RESULTS.md). Neither export replaces a serving model.
The self-contained [Colab notebook](../notebooks/Emotion_Accuracy_Colab.ipynb)
contains the necessary source files and installs its own temporary dependencies.
No project secrets, private recordings, credentials, or `.env` files are bundled.

## Data and references

The source is the official [CREMA-D repository](https://github.com/CheyneyComputerScience/CREMA-D),
pinned to commit `1658cd342dff90010aa843eaeebd53610a08b1dc`.
The downloader reads `processedResults/summaryTable.csv` and the repository's
Git LFS pointers. Each downloaded audio/video file must match its published
SHA-256 and byte count. A ZIP containing only LFS pointers cannot accidentally
be used as media. Downloads resume from verified files and stop on errors.

CREMA-D's human perception ratings are different for voice, face, and combined
audiovisual presentation. These are the reference labels for the three tasks.
The emotion in a filename records the actor's requested performance; it is
used only to balance pilot sampling. It is not substituted for perceived emotion.

The six target classes are angry, disgust, fear, happy, neutral, and sad.
The dataset cannot validate surprise. It also cannot establish text-emotion
accuracy: the same twelve sentences occur under different emotional deliveries.
Text evaluation remains a separate GoEmotions experiment; three-way conversational
fusion needs a suitable additional dataset and later a local domain check.

The repository specifies the Open Database License for the database and
Database Contents License for contents. The downloader retains `LICENSE.txt`.
The authors request their access form be completed; no personal form is submitted
automatically. Consult the linked source for the original license and form.

## Split and pilot

Actor IDs are sorted by a fixed SHA-256 ordering with seed `20261002`, independently
of their labels, model predictions, or demographic attributes. Every recording
from an actor belongs to one split. There is no frame-level random split.

| Purpose | Actors | Pilot clips |
|---|---:|---:|
| Fit voice and face heads | 49 | 588 |
| Fit fusion on unseen-by-heads actors | 12 | 144 |
| Select regularization and compare candidates | 15 | 180 |
| Locked final test | 15 | 180 |

The pilot selects two clips per requested emotion per actor, totaling 1,092
clips. Only the 912 development clips are downloaded/extracted in Colab.
For a full experiment set `PER_ACTOR = 0` in the notebook, which uses a separate
directory. Do not interpret the pilot as the full 7,442-clip benchmark.

Tied human majorities remain lists. Training and conventional macro F1 use
unique-majority examples. Set-valued top-1 accuracy includes tied examples.
Each result reports counts, ties, abstentions, class recall and a confusion matrix.
No-face cases remain abstentions for face classification and missing evidence
for fusion; they are not silently changed into reliable neutral predictions.

## What is trained

1. **Voice:** the audited SpeechBrain IEMOCAP encoder produces a frozen 768-value
   representation. A new six-class logistic classifier is trained on voice labels.
   Its current four-class head remains the baseline. The SpeechBrain revision is
   pinned and actual checkpoint hashes are recorded.
2. **Face:** MediaPipe's 52 blendshapes are sampled at 5 fps, summarized as means
   and standard deviations, and classified by a trained six-class logistic head.
   The current smoothed rules remain the baseline. This predicts perceived
   expression; it does not prove someone's internal emotional state.
3. **Audiovisual fusion:** a logistic classifier combines both six-class score
   vectors with face availability and coverage. It trains only on the separate
   fusion actor group, avoiding training on predictions of clips that trained
   the modality heads. It is compared to the current heuristic fusion, equal
   averaging, and each candidate modality alone on the same AV labels.

Each head searches C = 0.01, 0.1, 1, 10 and selects macro F1 on validation.
The exported models are JSON arrays, not executable pickle files. Exported
predictions are checked numerically against the fitted classifier.
Runtime model loading and API contracts remain unchanged.

## Running and saving

The notebook is designed for a free T4 GPU, with no paid upgrade, Drive mount,
or authentication token. [Colab does not guarantee free GPU availability](https://research.google.com/colaboratory/faq.html).
It stops with a clear message if CUDA is unavailable. Run cells in order and
resolve the first error before continuing. The feature cache rejects a changed
manifest or extraction implementation rather than mixing experiments.

The final notebook cell downloads `emotion_accuracy_results.zip`, including
the reference manifest, split report, environment versions, feature cache,
baseline/candidate predictions, validation metrics, and experimental heads.
Download this before the temporary runtime expires. Raw recordings are omitted.

To rebuild after editing source:

```powershell
.\.venv\Scripts\python.exe scripts/build_training_notebook.py
```

To prepare metadata and verify a two-clip local smoke run:

```powershell
.\.venv\Scripts\python.exe -m training.crema --root data/crema_pilot --per-actor 12 --smoke-media 2
.\.venv\Scripts\python.exe -m training.features --root data/crema_pilot --device cpu --limit 2
```

The trainer refuses an incomplete feature cache. Two clips verify execution,
not model accuracy. Training dependencies are separate from production requirements.

### Separate speech-to-text comparison

`training/asr.py` evaluates the installed `faster-whisper tiny` live decoder and
OpenAI Whisper `base` upload decoder on identical, complete public clips. Both
use English, beam size 5, temperature zero and no previous-text conditioning;
the live model retains its VAD setting. Reference and predicted text receive
the same Whisper English normalization, including number/contraction handling.
WER is total word edits divided by total reference words, not an average of
per-clip percentages. CPU latency excludes one warm-up and uses four threads.

```powershell
.\.venv\Scripts\python.exe -m training.crema --root data/crema_pilot --per-actor 12 --asr-media 2
.\.venv\Scripts\python.exe -m training.asr --root data/crema_pilot
.\.venv\Scripts\python.exe -m training.asr --root data/crema_pilot --candidate-only
```

This selects two clips per validation actor (30 total) independently of model
predictions. It compares transcription on acted, scripted sentences; it does
not test live turn boundaries, natural conversations, background-noise robustness,
or a before/after decoding change. The script uses installed model caches and
does not modify service settings. It writes `results/asr_validation.json`.

Measured on 2 October 2026, using the 30 selected validation clips (15 actors,
173 normalized reference words):

| Installed path | Word edits | WER | Median CPU time | 95th percentile |
|---|---:|---:|---:|---:|
| Live: faster-whisper tiny, int8 | 20 | 11.56% | 1.11 s | 1.52 s |
| Upload: Whisper base, float32 | 4 | 2.31% | 4.59 s | 5.84 s |
| Candidate: faster-whisper base, int8 | 14 | 8.09% | 3.08 s | 6.07 s |

[Full per-clip results](evaluation/asr_validation.json) include references,
hypotheses, normalization, versions, hashes and timings. This small scripted
validation comparison favors the larger models for transcription quality, at
higher CPU cost. The cached int8 base candidate reduces errors relative to
live tiny but takes about 2.78 times its median processing time, and does not
match the upload decoder's WER. The optional candidate command appends its
results to the existing baseline report using identical reference checksums.
This does not establish live conversational latency or justify silently
changing the production model. No new ASR weights were trained or installed.

Local verification on 6 October: thirty-eight pipeline/recovery/selection tests passed, including
isolated notebook imports, actor separation, ambiguous references, classifier
export equivalence, word-edit counting, safe archive import and paired actor
resampling, plus five real-HTTP download recovery cases. Interrupted response
bodies now retry automatically; see [download recovery](COLAB_DOWNLOAD_RECOVERY.md)
and the complete [replacement cell](../notebooks/recovery/Repair_CREMA_Download.py).
The [feature recovery](COLAB_FEATURE_RECOVERY.md) stage checks every development
record and resumes incomplete extraction before allowing training. Its complete
[replacement training cell](../notebooks/recovery/Recover_CREMA_Features.py) also works
with the original full-data notebook bundle.
The broader focused inference/fusion suite previously passed
63 tests before the final two packaging/ASR tests were added. Two downloaded
public clips completed real CPU speech/face/fusion feature extraction.

The received Colab ZIP additionally passed full prediction/metric reproduction.
To import a new pilot export into a new directory:

```powershell
.\.venv\Scripts\python.exe -m training.audit C:\Users\ahmad\Downloads\emotion_accuracy_results.zip --root data/colab_crema_pilot
```

The importer refuses an existing destination and checks against the verified
local manifest. For the full-data export use a new destination and pass
`--trusted-manifest data/crema_full/manifest.json` and a separate `--output`
directory. It preserves the original ZIP, loads no pickle files, and does not
activate the experimental models.

## Promotion and outstanding work

Validation scores guide selection; they are not independent final scores.
Do not integrate pilot heads directly. Freeze the final full-data model and
selection rules, evaluate the locked actors once, estimate uncertainty by actor,
check per-class regressions and missing-modality behavior, then measure local
CPU latency and run API/contract regressions before integration.

Text threshold/calibration work must use GoEmotions train/dev rather than the
previously reported test split. Broader ASR validation, a surprise-capable model,
and realistically labeled three-way conversational fusion remain separate
experiments. Public data gets development started; independently labeled local
English recordings are needed later to assess microphones, accents, lighting,
and natural conversations in the intended environment.

## Complete source files

- [Dataset preparation](../training/crema.py)
- [Feature extraction and baseline predictions](../training/features.py)
- [Classifier training, evaluation and export](../training/fit.py)
- [Transcription benchmark](../training/asr.py)
- [Export import, prediction reproduction and actor uncertainty](../training/audit.py)
- [Colab dependencies](../training/requirements-colab.txt)
- [Notebook builder](../scripts/build_training_notebook.py)
- [Data leakage and export tests](../tests/test_training_pipeline.py)
- [Actor-grouped linear follow-up](../training/regression_followup.py)
- [Independent follow-up reproduction and report](../training/report_followup.py)
- [Training-only nonlinear comparison](../training/nonlinear_screen.py)
- [Nonlinear prediction verification and report](../training/report_nonlinear_screen.py)

## Continue from the full-data export

The full-data import and linear follow-up are complete. Read
[the measured comparison](REGRESSION_FOLLOWUP_RESULTS.md) before any integration.
No new Colab extraction is required to compare heads on the cached features.

Reproduce the follow-up report and verify the entire exported prediction chain:

```powershell
.\.venv\Scripts\python.exe -m training.report_followup --root data/colab_crema_full --experiment data/crema_regression_followup_v2 --destination docs
```

The separate [nonlinear plan](NONLINEAR_SCREEN_PLAN.md) completed using training
actors only; [results and limitations](NONLINEAR_SCREEN_RESULTS.md) are saved.
For a fresh reproduction, choose a new output directory. The command refuses to
overwrite the existing experiment:

```powershell
.\.venv\Scripts\python.exe -m training.nonlinear_screen --root data/colab_crema_full --output data/crema_nonlinear_screen_v1
```
