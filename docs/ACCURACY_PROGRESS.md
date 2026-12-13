# Accuracy work checkpoint

**13 December final locked test:** the frozen candidate was scored once on the
1,229 test clips. Face and voice+face fusion candidates pass the revised (v2)
acceptance rule; the voice candidate fails it on sadness recall (21.1% vs 33.3%).
Recommendation: promote face and fusion, keep the current standalone voice label
for now. Serving models are unchanged until integration is approved. See
`docs/FINAL_TEST_RESULTS.md` and `docs/evaluation/crema_final_test.json`.

**6 October full export received and verified:** the user supplied
`C:\Users\ahmad\Downloads\emotion_accuracy_full_results.zip` (27,823,648 bytes;
SHA256 `4907cd312e626d38c030bbef1fa561e538ad15c61565a821988af97f0d678174`).
`training.audit` completed successfully, preserving the archive and all 6,213
feature records in `data/colab_crema_full`. All 1,224 validation predictions,
nine metric sets, three exported heads and source signatures match. No test
features were present. Earlier download/extraction-running entries below are
historical; the full Colab run completed.

`docs/FULL_DATA_RESULTS.md` and `docs/evaluation/crema_full_per_class.json` report
the results. Voice accuracy changed 59.42% to 58.61%, face 36.34% to 57.12%,
learned AV fusion 41.71% to 57.85%; equal averaging reached 61.69%. Voice sadness
recall remains worse (26/67 to 19/67). Model promotion is still blocked by
class trade-offs and missing independent final-test evidence.

Completed the declared linear follow-up with nine configurations per component
and three actor-grouped folds. Output: `data/crema_regression_followup_v2`.
The first run stopped after voice CV because an export check used a stricter
relative tolerance than the original fitter. Maximum observed discrepancy was
0.000000304 probability, from float32 scaler rounding. The repaired check uses
the original tolerance and additionally requires identical class decisions.
The resumed run verified the previous plan, actor folds, baseline metrics and
trial screens before reusing its nine completed voice trials; both directories
and source/provenance hashes remain preserved.

The follow-up reached 65.92% voice, 59.68% face and 62.22% learned-fusion
accuracy, but sadness recall was 25.37%, 8.96% and 28.30%, respectively. None of
the 27 configurations passed all training-fold regression checks. These are
research fallbacks, not replacements. `training.report_followup` independently
reproduced all 1,224 validation predictions through the full exported JSON
chain and all ten metric sets. See `docs/REGRESSION_FOLLOWUP_RESULTS.md` and
`docs/evaluation/crema_followup_audit.json`.

The next bounded experiment follows `docs/NONLINEAR_SCREEN_PLAN.md`: six small
MLP configurations per modality on training actors only, output
`data/crema_nonlinear_screen_v1`. All twelve settings converged; none passed the
provisional screen. All saved out-of-fold prediction sets and metrics reproduced
exactly. No validation or test features were opened by that experiment.

Important protocol limitation discovered: face-baseline training sadness
precision is 1/1 = 100%, with recall only 1/436. Matching a precision estimate
with denominator one is not a defensible production target and distorts the
research fallback ranking. Even ignoring that condition, every tested nonlinear
face model still exceeds the neutral-recall loss allowance. Do not retrospectively
relax the screen and claim success. See `docs/NONLINEAR_SCREEN_RESULTS.md` for
all twelve trials, the diagnosis and the next representation/acceptance-protocol
work. Thirty-eight focused tests passed. No processes remain running.

The original extraction/fitting code, imported experiment and serving models
are preserved. No final-test clips have been evaluated or models activated.

**5 October missing-feature recovery:** the user reported a missing
`features/1032_TAI_DIS_XX.npz` during fitting. The previous media download had
completed 12,426/12,426. The extraction cell/output was no longer present in the
live notebook, leaving the original extraction failure unknown. Added
`training/recovery.py` and the complete replacement cell
`notebooks/recovery/Recover_CREMA_Features.py`; training now resumes missing features
and checks all development records before fitting. Extraction/fitting sources,
models and labels are unchanged. All 29 local checks passed, and the new checker
accepted all 912 existing pilot records. See `docs/COLAB_FEATURE_RECOVERY.md`.

After a further usage-limit interruption, the user reconnected Chrome. The live
notebook was claimed as tab 2088588591. Colab allocated a T4 with no experiment
source files, so the earlier temporary cache was unavailable. The revised
training cell is saved in the existing notebook, combining recovery and fitting.
Run all was requested: setup passed and downloading reached 2,400/12,426 at the
first recorded checkpoint. This new run is pending; inspect the current tab
before reporting progress. Its feature counts/results are not yet available.
The exact first missing clip was also checked locally: both official media
checksums matched, and the unchanged CPU extractor created a valid feature
record successfully. See `docs/evaluation/crema_missing_feature_probe.json`.
This narrows the diagnosis but does not prove the earlier Colab failure's cause.

**5 October download repair:** the user supplied the next failure log, with
progress through 4,200/12,426 and a connection reset during streamed body
reading (`ChunkedEncodingError`). Added complete-file retries while preserving
verified media, size/SHA256 checks and reserved-test exclusions. Nineteen local
pipeline tests passed, including five real-HTTP download failure cases. The
full notebook now contains a persistent repair in its download cell; the local
pilot bundle is also rebuilt. See `docs/COLAB_DOWNLOAD_RECOVERY.md` and the
complete replacement cell `notebooks/recovery/Repair_CREMA_Download.py`.
The existing Colab GPU session was still connected; it was not reset.
The repaired cell reported 4,270 existing complete-size media files and then
rechecked checksums while continuing downloads. Progress reached 5,300/12,426,
beyond the previous failure point. Feature extraction, fitting and export were
queued with Run cell and below starting from cell 5. The saved live downloader
SHA256 was `b77d311f3b4b88a93c64fb7717ca72b450ee50861ea9278f3854e166de94cecd`,
matching the locally tested repair applied to the original bundle. Proof is
`data/colab_crema_pilot/download_repaired_20261005.png`. The full download and
training were still pending at this checkpoint; these are observed counts,
not a completion claim. No additional file upload or extension permission was used.

**Earlier 5 October update:** the full-data tab/runtime was disconnected, with saved
download output through 7,100 of 12,426 files and no full result ZIP in Downloads.
Reopened the same saved notebook, connected a T4 and requested Run all again.
The restarted execution passed setup/tests and reached the download stage;
400 of 12,426 files were observed in its new progress output. No full-data
scores were available. Proof is saved at
`data/colab_crema_pilot/full_data_resumed_20261005.png`.
Do not assume the earlier 4 October execution is still running. See
`docs/MODEL_BETTERMENT_PLAN.md` for the sadness diagnosis and proposed selection
changes; those model changes have not been applied to the running experiment.

Updated 4 October 2026 for Ahmad Sheraz. This is a project work log, not a final
accuracy claim. No service deployment or experimental-model activation occurred.

## Completed

- Recovered the 2 October Colab export supplied by the user:
  `C:\Users\ahmad\Downloads\emotion_accuracy_results.zip`.
- Preserved the ZIP and extracted it to `data/colab_crema_pilot/` after auditing
  all members, manifests, source hashes, feature records and exported predictions.
- Reproduced all nine metric sets from 180 validation predictions and all three
  exported classifiers. No final-test features were in the archive.
- Added actor-level paired uncertainty estimates and the plain-language report
  `docs/COLAB_PILOT_RESULTS.md`. Sadness/neutral regressions prevent automatic
  promotion despite improved aggregate validation scores.
- Added `training/audit.py` and archive/weight/bootstrap checks. Fourteen
  pipeline tests passed locally. Notebook code compilation and whitespace
  validation passed. The earlier application tests were not rerun because
  this continuation did not change application inference code.
- Recorded the third, already-completed ASR comparison in
  `docs/evaluation/asr_validation.json`: cached faster-whisper base int8 had
  14 errors in 173 words, with median CPU processing time 3.08 s. The live tiny
  baseline had 20 errors and median 1.11 s. Live configuration remains unchanged.

## Running in Colab

Original pilot:
https://colab.research.google.com/drive/11nPpYevv2X1oiIDglwf1Tj9C_RRg21vy

Separate full-data follow-up:
https://colab.research.google.com/drive/1qG2L5fqOonB_hYKfzlIoU05R24NYYiJD

The full-data notebook was copied through Colab, renamed
`Emotion_Accuracy_Full_Data.ipynb`, configured with `PER_ACTOR = 0`, and started
with Run all. A free Tesla T4 was allocated and setup/tests passed. At the last
observed checkpoint it was downloading development media: 3,500 of 12,426
audio/video files had been verified/downloaded. This count is historical;
inspect the live notebook before reporting current progress.

The partitions contain 4,005 head-training, 984 fusion-training, 1,224 validation,
and 1,229 reserved-test clips. Only the 6,213 development clips are downloaded.
The same actor assignments, feature extraction and classifier search are retained.
No reserved test predictions have been produced.

Queued cells extract features, train and compare classifiers, then download
`emotion_accuracy_full_results.zip`. This result did not exist at this checkpoint.
If a cell fails, inspect its first error rather than proceeding to later stages.
Do not interpret a copied pilot output or merely queued cell as a completed full run.

The exact downloaded notebook snapshot is preserved under
`data/colab_crema_pilot/Emotion_Accuracy_Full_Data.running.ipynb`.
A version without outputs or execution metadata is saved at
`notebooks/Emotion_Accuracy_Full_Data.ipynb`.
The full run uses the original reviewed source bundle plus the console-helper
repair; the newer pilot notebook builder also contains the local audit tooling.

## Resume after the full run

1. Inspect the existing full-data Colab tab; do not launch a duplicate run.
2. Look in Downloads for `emotion_accuracy_full_results.zip`. Keep the Colab
   tab open for the browser download and preserve the ZIP before runtime expiry.
3. Audit into a new directory using the already prepared trusted full manifest:

   ```powershell
   .\.venv\Scripts\python.exe -m training.audit C:\Users\ahmad\Downloads\emotion_accuracy_full_results.zip --root data/colab_crema_full --trusted-manifest data/crema_full/manifest.json
   ```

4. Review full validation scores, class regressions and equal-average fusion.
   Full and pilot validation have different clip counts; compare full baselines
   against full candidates, and use a shared clip subset for any direct pilot
   versus full-head comparison.
5. Freeze the final experiment before evaluating reserved actors. Final-test
   extraction/evaluation, CPU timing, missing-modality checks, calibration and
   serving integration are still outstanding. Do not promote the pilot JSON.
6. Text calibration must use train/dev, never the previously reported test set.
   Surprise and realistic text/voice/face fusion need an additional labeled dataset.

The user approved the Chrome extension's local-file access for one upload only.
That upload already happened, and the user was told to disable the permission.
This continuation used ordinary Colab editing/copying and no additional upload.
Do not enable or reuse that permission without a new, necessary authorization.
