# Recovering missing CREMA-D features

The full-data fitting step reported a missing
`features/1032_TAI_DIS_XX.npz`. An NPZ is the numerical voice/face features and
baseline predictions extracted from a clip. Downloading its WAV and FLV media
does not create this file; feature extraction must finish first.

## What was established

- The saved download output reached all 12,426 development media files.
- Fitting then encountered a missing feature record. The cache was incomplete.
- When inspected, the live notebook no longer contained its separate extraction
  cell. Its original error/output was not available, so the cause of that
  earlier incomplete extraction could not be determined from the fitting trace.
- After the usage-limit interruption, Chrome had to be reconnected. Colab
  allocated a T4 runtime without the previous experiment source files. Setup
  and downloading therefore had to run again.

Do not infer bad model weights, a bad emotion label or a corrupt recording
solely from this `FileNotFoundError`.

## Recovery implemented

`training/recovery.py` checks every expected development feature file against the
manifest. It checks the manifest signature, voice/face dimensions, finite
values, sample IDs and the presence of baseline metadata. Reserved test clips
are excluded from the requirements and from extraction.

If features are missing, it verifies/reuses available media, resumes the original
extractor, and checks the complete cache again. It starts fitting only after
the extractor succeeds and every required feature passes. Invalid files stop
the process with a clear error and are preserved for investigation.

Each subprocess streams its output and appends it to
`data/crema_full/recovery.log`, so a later fitting error cannot obscure the first
failing stage. Existing valid features are reused by the extractor when the
original runtime's files and experiment signature are still available.

The complete replacement training cell is
`notebooks/recovery/Recover_CREMA_Features.py`. It contains the recovery helper and the
required console helper, resumes features, checks completeness, runs fitting,
and displays the validation table. Paste it over the old fitting cell if
needed, after running setup and download. The saved full-data Colab notebook
has already been updated through its editor; no additional file upload was used.

The recovery wrapper preserves `training/features.py`, `training/fit.py`,
pretrained weights, actor assignments and perception labels. It does not skip
missing clips to manufacture an accuracy result, and it does not activate an
experimental model in the application.

## Verification

- 29 local pipeline/recovery tests passed.
- New cases cover missing files, wrong dimensions, NaNs, incorrect sample IDs,
  truncated archives, failed extraction, successful-but-incomplete extraction,
  complete-cache reuse, and mismatched manifests.
- The new checker accepted all 912 records in the previously audited pilot
  cache, with zero missing or invalid records.
- Both notebook versions compile. The helper embedded in the replacement cell
  matches the tested source.
- The exact missing clip, `1032_TAI_DIS_XX`, was downloaded from the pinned
  official revision and both media checksums matched. The unchanged extractor
  successfully produced its voice/face feature record on the local Windows CPU.
  The new checker accepted that record. See
  `docs/evaluation/crema_missing_feature_probe.json`. This does not establish
  the cause of the earlier Colab GPU interruption.

Full-data validation is still pending; these checks establish workflow
correctness, not improved emotion accuracy.
