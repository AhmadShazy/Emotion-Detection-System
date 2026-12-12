# Model accuracy review

Prepared for Ahmad Sheraz on 30 September 2026.

**4 October follow-up:** the public-data Colab pilot has now trained experimental
voice, face and AV fusion heads. [Verified results and remaining regressions](COLAB_PILOT_RESULTS.md)
supersede the pending-pilot statements below. Serving weights remain unchanged;
the original audit and measured text correction are retained here as historical evidence.

The text pipeline now performs better on a labeled public benchmark. Speech,
face and fusion inference also received targeted corrections, but their
real-world accuracy improvement has **not** been measured: the repository has
18 audio recordings without reference emotions/transcripts and no labeled face
or synchronized multimodal evaluation set. No model weights were retrained.

## Models and what they actually predict

| Stage | Current model | Actual task and boundary |
|---|---|---|
| Text | `SamLowe/roberta-base-go_emotions` | English, 28 independent emotion scores. The application selects one label and maps it to seven core emotions. |
| Voice | `speechbrain/emotion-recognition-wav2vec2-IEMOCAP` | Four classes: happy, angry, sad, neutral. It cannot independently identify fear, surprise or disgust. Requires 16 kHz mono input. |
| Uploaded speech transcription | OpenAI Whisper `base` | Converts speech to text; it does not classify emotion. |
| Live speech transcription | faster-whisper `tiny`, CPU int8 | A separate transcription model/backend with different quality and latency characteristics. |
| Face | MediaPipe FaceLandmarker | Produces landmarks and blendshape coefficients. This project's five emotion labels come from handwritten rules, not a trained emotion classification head. |
| Fusion and output | Python rules | Weighted top-label voting over seven core states, history-based confidence, then keyword refinement to the 15 output fields. This is not a learned multimodal model. |

The text model's multilabel outputs are documented in its
[model card](https://huggingface.co/SamLowe/roberta-base-go_emotions).
The speech model's training domain and required audio format are documented by
[SpeechBrain](https://huggingface.co/speechbrain/emotion-recognition-wav2vec2-IEMOCAP).
MediaPipe's outputs are defined in the
[Face Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker).

## Measured text improvement

The complete official GoEmotions test split was evaluated once with the installed
RoBERTa checkpoint. The same cached model predictions were scored through the
old and corrected application logic. This isolates the effect of application
changes; it does not attribute the improvement to retraining.

| Metric | Before | After |
|---|---:|---:|
| Top-1 core prediction belongs to the gold label set; 5,427 examples | 66.41% | 71.73% |
| Accuracy on examples with exactly one gold core label; 4,968 examples | 65.76% | 70.75% |
| Macro F1 on those 4,968 examples | 0.5100 | 0.6481 |
| Surprise-family recall; 488 single-core-label examples | 0.00% | 55.53% |

The overall increase is **5.33 percentage points**. Macro F1 gives each of the
seven classes equal weight, so it exposes failures that a large neutral/happy
class can hide. The old mapping made the surprise class unreachable from text.

Gold labels are mapped independently using Google's
[published GoEmotions-to-Ekman mapping](https://github.com/google-research/google-research/blob/master/goemotions/data/ekman_mapping.json).
The evaluated dataset is the
[official test split](https://github.com/google-research/google-research/tree/master/goemotions/data).
All examples, including ones with multiple gold emotions, remain in the first
metric; only the single-core-label subset is used for the conventional
confusion matrix and macro F1. No thresholds or weights were fitted to the test
set, and no examples were selected based on their predictions.

These results are **not** the model card's 28-label exact-match metric, final
15-label adapter accuracy, multimodal accuracy, or accuracy on Pakistani
English conversations. They validate a particular seven-core-label task on
English Reddit comments. Some per-class recalls fall slightly even though the
overall score and macro F1 improve; see the full confusion matrices.

Machine-readable evidence:

- [Before](evaluation/text_baseline.json), source checkout `a2e7be230079aaa77d5c68dc2056793530fc3778`.
- [After](evaluation/text_after.json), including paired comparison.
- Both reports record checkpoint revision, dataset SHA-256 hashes and per-example IDs/predictions.

## Corrections made

| Area | Failure found | Change |
|---|---|---|
| Text mapping | `surprise` matched happy before reaching the surprise branch; curiosity, confusion and realization were also assigned to different families. | Align all four with the dataset's published surprise family. |
| Long text | More than the model's token limit could raise an exception and return an empty result. | Explicit 512-token truncation. Only the first window is classified; full-document chunk aggregation remains future work. |
| Missing text model output | An empty prediction list became a neutral state with full reliability, reducing a valid voice score. | Treat missing predictions as an absent modality. |
| Speech input | Direct SER inference ignored the file rate and interpreted stereo channels as separate batch members. | Resample to 16 kHz and mix to mono in one shared waveform inference method. Live and upload share label decoding. |
| Silent uploads | Whisper skipped silence but SpeechBrain still classified it. | Apply the existing silence gate before both models. The energy gate is not a general speech/noise detector. |
| Transcription filtering | Valid utterances such as `thanks`, `no`, `OK` and `bye` were blacklisted. | Reject only empty/punctuation-only text at this stage; use acoustic/decoder evidence for silence. |
| English decoding | Short speech used automatic language detection; live used greedy decoding. | Explicit English, deterministic decoding, configurable beam search (default 5), and live VAD. Context carryover is disabled to reduce repetition loops. WER improvement is unmeasured. |
| Live segment filtering | A second no-speech filter discarded segments the decoder had retained using both acoustic and text scores. | Use the decoder's accepted segments. |
| Face rules | An open jaw alone meant surprise; cheek squint alone meant happy. | Require a smile for happy, and raised brows plus jaw/eye evidence for surprise. These conservative rules need labeled-video evaluation; recall may decrease. |
| Face smoothing | A window of N included N+1 frames. | Use exactly N frames. |
| Fusion availability | Zero-confidence or zero-reliability modalities could trigger a conflict and change weights. | Exclude unavailable evidence before conflict detection and voting. |
| Empty-turn history | Repeated missing input raised neutral confidence. | Do not add evidence-free turns to history; confidence remains zero. |
| Fusion score distribution | A 0.10 lone prediction became 0.94 after assigning all leftover mass to the winner. | Spread unknown mass across core classes instead of treating uncertainty as support. Scores remain uncalibrated. |
| Adapter | Replacing the winner's score with smoothed confidence could make a different emotion the largest score; refinements duplicated mass. | Preserve the current-turn distribution and transfer mass when refining a label. Keep temporal confidence separate. |
| Adapter word matching | `new` matched `ew`, `though` matched `ugh`, and `gloves` matched `love`. | Match word boundaries and explicitly supported stems. This is still keyword logic, not contextual emotion inference. |
| Rounding | Correcting all rounding error in the winner could let a runner-up overtake it. | Use largest-remainder rounding, checked across 3,000 randomized modality combinations. |
| Contract examples | Truncated session IDs allowed unrelated examples to share history; the neutral example actually predicted happy. | Give each scenario an independent session, clear it before generation, and use a verified neutral sentence. |

## Validation and limits

`tests/test_model_accuracy.py` reproduces inference failures and guards the fixes.
The existing API, authentication, upload and live WebSocket checks remain in
place. Regression tests demonstrate behavior, not statistical accuracy.

Final verification: **128 tests passed**, including the real-model HTTP and
WebSocket checks. Python compilation and `git diff --check` passed. During
testing, the configured LLM forwarding URL was overridden to empty in the test
process so validation did not send messages to another service.

[Media inference results](evaluation/media_inference.json) record real model
load checks, all 18 local recordings through SER, and three recordings through
both upload and live pipelines. They omit transcripts and carry no ground-truth
accuracy claim. The blank-frame test only checks correct handling of no face.
Timings are local smoke-test timings with four PyTorch threads, not Cloud Run
latency guarantees.

For the three recordings checked end to end, live analysis took 2.124–3.137
seconds and upload analysis took 8.630–13.562 seconds. These are different model
and audio-window paths; they are not a controlled before/after speed comparison.

The JSON keys and 15-class vocabulary are preserved. Probability values change
deliberately; unsupported refinements may now be zero. Consumers should consult
the updated [contract](../contract/CONTRACT.md). No service was deployed.

## Reproduce the text evaluation

Download `test.tsv`, `emotions.txt` and `ekman_mapping.json` from the official
data directory into `data/evaluation/goemotions/`. This directory and the raw
prediction cache are ignored by Git. The checked-in reports contain public
example IDs, labels and aggregate metrics, not comment text.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe scripts/evaluate_text_emotion.py --data-dir data/evaluation/goemotions --output data/evaluation/current.json --prediction-cache data/evaluation/goemotions/predictions.json
```

To compare application logic using identical cached predictions:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_text_emotion.py --data-dir data/evaluation/goemotions --output data/evaluation/comparison.json --prediction-cache data/evaluation/goemotions/predictions.json --reuse-predictions --baseline docs/evaluation/text_baseline.json
```

The comparison refuses a different dataset, sample order or model revision.
The evaluator targets the seven-core fusion decision, before keyword refinement.

To repeat the real-media operational check:

```powershell
.\.venv\Scripts\python.exe scripts/validate_model_inference.py --output data/evaluation/media_inference.json
```

## Next accuracy work

The next stage now has a [public-data/Colab implementation](PUBLIC_DATA_TRAINING.md):
actor-separated CREMA-D manifests, checksum-verified downloads, frozen feature
extraction, experimental six-class voice/face heads, and AV fusion training.
The two-clip local smoke run verifies execution only. Consult the new workflow
document for the pilot/final-test boundary and remaining text/ASR/three-way tasks.

1. **Create reference annotations.** Label voice emotion independently of text;
   transcribe speech manually for word error rate; label visible facial
   expressions separately from reported emotions. Synchronized clips are needed
   to evaluate fusion. Keep uncertain cases explicitly uncertain.
2. **Use disjoint splits.** Keep speakers/people and recording sessions separate
   across training, validation and final testing. Tune only on validation data.
3. **Evaluate each stage.** Use macro F1, per-class recall and confusion matrices
   for emotion classifiers, WER for ASR, and end-to-end core-emotion accuracy for
   fusion. Include neutral speech, low light, glasses, background noise and short
   replies in the intended English-speaking domain.
4. **Replace or train the face emotion head.** MediaPipe can remain the feature
   extractor, but a trained classifier needs labeled expression data. Rule-only
   changes cannot establish a robust facial-emotion accuracy claim.
5. **Expand voice classes if required.** Fine-tuning this four-output classifier
   without changing its head will not add fear, surprise or disgust. Any larger
   checkpoint must be compared for both class coverage and CPU latency.
6. **Calibrate and learn fusion only after collecting labels.** Current modality
   weights, confidence boosts, conflict preferences and temporal weighting are
   handcrafted. Disagreement is not proof that someone is concealing an emotion.
7. **Compare ASR size and beam settings on references.** A larger live model or
   beam may cost latency without improving the target recordings. The current
   `tiny`/`base` choices remain; no unmeasured weight replacement was made.

Avoid training on model-generated pseudo-labels and calling agreement with those
labels accuracy. The corrected text mapping is the measured improvement in this
change; the other modality fixes are verified engineering behavior awaiting a
labeled domain benchmark.

## Complete updated source files

- [Text inference](../src/text_emotion/analysis.py)
- [Speech-emotion inference](../src/ser/ser_engine.py)
- [Upload speech pipeline](../src/interactive_modes.py)
- [Live pipeline](../src/streaming/call_session.py)
- [Face analysis](../src/faceexpression/mediapipe_analyzer.py)
- [Fusion](../src/streaming/emotion_state_manager.py)
- [Shared state builders](../src/streaming/unified_pipeline.py)
- [Output adapter](../src/streaming/llm_adapter.py)
- [Score rounding](../src/core/emotion_scores.py)
- [Configuration](../src/core/config.py)
- [Text evaluator](../scripts/evaluate_text_emotion.py)
- [Real-media validation](../scripts/validate_model_inference.py)
- [Contract example generator](../scripts/generate_contract_payloads.py)
- [Inference regression tests](../tests/test_model_accuracy.py)
- [Contract tests](../tests/test_contract.py)
