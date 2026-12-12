# Improving the weaker emotions

Prepared for Ahmad Sheraz, 5 October 2026.

The goal is reliable performance across the requested emotions and modalities.
An improved average alone is insufficient to activate a replacement. The
original serving models remain intact; the pilot trained separate experimental
classification layers over frozen features.

## What the sadness errors show

The pilot's voice validation subset has eleven uniquely labeled sad clips:

| Prediction for those eleven clips | Original | Candidate |
|---|---:|---:|
| Sad | 6 | 2 |
| Neutral | 5 | 3 |
| Fear | 0 | 4 |
| Disgust | 0 | 2 |

Sadness recall (the fraction of actual sad clips recovered) fell from 6/11 to
2/11. On all uniquely labeled voice validation examples, false sadness
predictions fell from 19 to 9, but sadness precision also fell: 6/25 = 24.00%
to 2/11 = 18.18%. The decline is not explained away by improved sadness precision.
See the [reproduced diagnosis](evaluation/crema_pilot_sadness_diagnosis.json).

The pilot used only 27 clearly labeled sad voice training examples. The full
development experiment has 209 such training examples and 67 sad validation
examples. These larger counts reduce dependence on a handful of clips; they
do not guarantee better recognition.

Two implementation facts matter:

- `training/fit.py` already uses `class_weight="balanced"`. Simply enabling
  class weighting is therefore not a new remedy. Balanced weighting increases
  the loss contribution of rarer classes; it does not create more distinct
  examples. [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- Model selection currently chooses the best average macro F1 across six
  classes, with no per-class regression constraint. Even that balanced average
  can rise while one emotion declines. This is a gap in the selection rule for
  the user's stated goal of improving all modalities and their fusion.

Possible contributors include the small and uneven training sample, overlapping
voice features between emotions, and the choice of classifier/settings. The
observed confusions do not establish which explanation is causal.

## Ordered experiments

1. **Complete the full-data baseline experiment.** Keep its current settings
   unchanged so it measures the effect of using more data. Compare candidates
   with baselines on the same 1,224 validation clips. Use the same pilot clip
   subset if directly comparing pilot-trained and full-data-trained heads.
   The 1,229 final-test clips remain reserved.
2. **Measure every class before choosing a model.** Report support, precision,
   recall and F1 for all six classes, including sadness and neutral. Record
   actor-level uncertainty. Treat large, repeatable regressions as reasons to
   reject promotion even when average F1 improves. A numeric tolerance must be
   declared before final testing; the eleven-clip pilot should not set it alone.
3. **Compare a small, declared set of training choices.** Compare unweighted,
   balanced and modestly adjusted class weights, plus regularization, inside
   training actors. Use actor-grouped cross-validation so a person's recordings
   do not appear in both sides of a fold. Do not search hundreds of variants
   against the same outer validation set. [Grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)
4. **Inspect persistent errors before adding complexity.** Review confused
   development clips and their independent modality labels; retain uncertain
   labels as uncertain. If a linear classifier still fails, compare a small
   nonlinear head on the same cached features. Only then consider partial
   fine-tuning of the speech encoder or a different facial-expression model.
   These are proposed experiments, not improvements already demonstrated.
5. **Rebuild and test fusion after modality selection.** Compare the learned
   fusion against equal averaging and each modality on identical AV labels.
   Check calibrated confidence and missing-face/poor-audio cases. Calibration
   helps interpret confidence; it does not automatically repair misclassification.
   Keep fusion training actors separate from modality-head fitting actors.
6. **Freeze, test once, and integrate selectively.** Freeze models and all
   thresholds before scoring the reserved actors. Measure CPU latency and API
   behavior. Promote only candidates supported by those results; retain the
   existing component wherever replacement evidence is insufficient. Finally,
   assess natural English recordings from the intended microphone/camera setup.

Any tuned decision rule needs data separate from the classifier's fitting
examples; tuning on the same examples risks overfitting.
[Threshold-tuning guidance](https://scikit-learn.org/stable/modules/classification_threshold.html)
The project's six-class task requires a multiclass decision policy; a binary
threshold helper cannot simply be applied as a drop-in replacement.

## What counts as better

| Area | Evidence required before replacement |
|---|---|
| Voice | Broader emotion coverage plus acceptable per-class precision and recall, especially sadness and neutral |
| Face | Stronger expression classification without hiding neutral/sadness regressions or missing-face cases |
| AV fusion | Benefit over existing fusion and simpler alternatives on the same labels; no confident output from missing evidence |
| ASR | Lower word error rate with acceptable measured processing time and live turn behavior |
| Text | Changes developed on train/dev, then independent evaluation; no further tuning against the previously reported test split |
| Three-way fusion | A dataset with appropriate text, voice and face emotion references; CREMA-D alone cannot validate it |

No accuracy percentage is promised. More data, larger models and training for
longer are experiments whose value must be measured. Increasing the frequency
of sad predictions alone can increase false sadness alarms. Neither hardcoded
label overrides nor increased displayed confidence establish improvement.

## Current execution

**6 October update:** the full export has arrived and passed the complete audit.
See [full-data results](FULL_DATA_RESULTS.md). The declared linear comparison
has also completed: aggregate accuracy improved, but no configuration passed
all training-fold regression checks. See [follow-up results](REGRESSION_FOLLOWUP_RESULTS.md).
The bounded [nonlinear screen](NONLINEAR_SCREEN_PLAN.md) also completed six small
classifiers per modality using training actors only. See [its results and the
one-example face-precision limitation](NONLINEAR_SCREEN_RESULTS.md). None passed
the provisional screen, even when that unreliable precision condition is ignored.
The next step is a support-aware acceptance protocol and review of training
errors before a declared representation/encoder experiment. Final-test actors
remain locked. The execution history below is retained only as background.

The initial full-data run disconnected before completion; its last saved
download output reached 7,100 of 12,426 media files. On 5 October, the notebook
was reopened, a T4 connection was established, and Run all was requested again.
The restarted execution passed setup/tests and reached the media download stage.
The new execution must be checked live; no full-data result archive was present
in Downloads when this plan was written. The pilot ZIP and audit remain safe
in the project. See [the continuation log](ACCURACY_PROGRESS.md).
