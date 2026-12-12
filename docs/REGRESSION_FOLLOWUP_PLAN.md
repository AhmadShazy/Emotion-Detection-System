# Full-data regression follow-up: declared experiment

6 October 2026. The imported full-data experiment is preserved unchanged.

This follow-up reuses frozen features and keeps all final-test actors locked.
It tests nine linear-classifier configurations per component: C in 0.01, 0.1,
1.0, crossed with no class weighting, balanced weighting, or square-root
inverse-frequency weighting with a 1.5 sadness multiplier. Custom weights are
computed from each fitting fold and normalized to average sample weight one.

Use three actor-grouped folds inside the 49 modality-training actors. Fit
scalers inside each fold. Select modality settings using their pooled
out-of-fold predictions, then refit on the 49 actors. The 12 separate fusion
actors fit/select fusion, also using three actor-grouped folds. The 15 existing
outer-validation actors are scored only after these choices are fixed.

The research selection screen requires macro F1 at least the baseline, accuracy
no more than one percentage point below it, no sadness precision/recall loss,
and at most five percentage points recall loss for each other class. These are
explicit provisional research tolerances, not a claim that smaller losses are
acceptable to the user or sufficient for production. Report every class anyway.

Choose highest macro F1 among configurations passing that screen. If none pass,
retain a clearly marked research candidate with the smallest worst shortfall
against the screen, breaking ties by macro F1. Do not call that fallback an
approved replacement. Apply the same screen to the outer-validation results.

Compare learned fusion with fixed 25%, 50%, 75% voice averages, selected using
the fusion-training actors only, and with each modality alone on the same AV
labels. Export all selected linear heads as portable JSON; verify their
predictions against the fitted estimators. This run does not train the encoder,
change application architecture, alter labels, or activate production weights.

The outer validation has already been used during prior development; its scores
remain development evidence. Even a passing screen requires frozen independent
test evaluation, latency and contract checks before promotion. If the declared
search still leaves regressions, report that limitation instead of repeatedly
tuning against the same validation actors.
