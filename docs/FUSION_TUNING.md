# Fusion settings check (flaw #11) — Ahmad Sheraz

18 December 2026. The fusion numbers used to be written straight into the code
with no record of where they came from. They are now settings in
`src/core/config.py` (`FUSION_WEIGHT_*`, `FUSION_TRUST_*`,
`CONFLICT_*_FACTOR`, `TEXT_SHORT_*`, `TEXT_PUNCTUATION_BONUS`). The defaults
are the old values, so the payload is unchanged. This page records how the
defaults were checked. Full numbers: `docs/evaluation/fusion_tuning.json`.
Script: `scripts/tune_fusion.py`.

## Method

- **Data:** cached CREMA-D development features (`data/colab_crema_full`).
  Settings were **chosen** on the 15 validation actors (1,224 clips) and
  **checked** on the 12 fusion_train actors (984 clips). The 15 locked test
  actors were never loaded.
- **Gold:** CREMA-D multimodal human vote. Accuracy and macro F1 count clips
  with one majority label.
- **Words:** each clip's scripted sentence through RoBERTa (the app's text
  model). One fresh session per clip, so smoothing plays no part.
- **Rule, fixed before the run:** change a default only if validation accuracy
  rises by at least 1 point, macro F1 does not fall, the actor bootstrap
  interval for the accuracy gain stays above zero, and fusion_train moves the
  same way.

## Results

| Path | Setting | Validation acc | Validation F1 | fusion_train acc | fusion_train F1 |
|---|---|---:|---:|---:|---:|
| Served (learned heads) | current (face 0.3) | 60.21% | 0.537 | 68.35% | 0.657 |
| Served (learned heads) | best (face 0.5) | 61.08% | 0.552 | 69.75% | 0.669 |
| Rules fallback | current | 42.06% | 0.233 | 39.72% | 0.226 |
| Rules fallback | best (face 0.4, text 0.45, doubted 0.25) | 43.37% | 0.236 | 39.40% | 0.214 |

- **Served path:** the best setting gains +0.87 points of accuracy (actor
  bootstrap 95% interval +0.09 to +1.67), +1.5 points of macro F1, and sad
  recall 15.1% → 18.9%. fusion_train moves the same way (+1.4 points). It
  misses only the 1-point bar, so **the default is kept**. Raising
  `FUSION_WEIGHT_FACE` to 0.5 is a reasonable later change if more data
  agrees.
- **Rules path:** the gain does not hold (interval includes zero;
  fusion_train accuracy and F1 fall). **Defaults kept.**
- **Conflict factors:** only the rules path uses them; no setting held up.
- **Text weight:** cannot be judged on CREMA-D. The 12 sentences were written
  to carry no emotion; RoBERTa reads 9 of them as neutral, 2 as surprised and
  1 as happy. A heavier text weight therefore only pulls clips towards neutral
  here (text 0.4: 56.8%, 0.8: 32.4%), while in real conversations the words
  are the strongest single signal (GoEmotions text accuracy 72.2%). Kept at 0.3.
- **Text reliability rule (short text, "!" / "?"):** not exercised. Every
  CREMA-D sentence has 3+ words and no "!" or "?". Kept as a documented
  heuristic.
- **Trust values:** they multiply into the same weight as the base weights, so
  tuning the base weights covers them. Kept.

## Limits

- Text is the scripted sentence, not the app's speech-to-text output (2–12%
  word error rate; see `docs/LIVE_VS_UPLOAD.md`).
- The rule face reading in the cache has no per-frame shares, so the rules
  path uses its one-hot reading. The served path uses the trained face head,
  as the app does.
- The fusion_train actors trained the learned voice+face head, so served-path
  accuracy there is higher than on new people. No fusion weight was chosen on
  them.

Not covered here (other Phase 3 threads): tone confidences, face blendshape
`THRESHOLD`.

Re-run: `python -m scripts.tune_fusion --root data/colab_crema_full`
(needs the feature cache and the RoBERTa model).
