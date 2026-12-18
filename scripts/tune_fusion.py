"""
scripts/tune_fusion.py
======================
Checks the fusion settings in src/core/config.py (FUSION_WEIGHT_*,
CONFLICT_*_FACTOR) against human labels, without touching the locked test
actors (flaw #11, FYP 2 Phase 3). Read-only: it changes no setting and writes
one JSON report.

Data
----
CREMA-D clips from the cached development features (training/features.py
output, default data/colab_crema_full). Every clip has a voice embedding,
SpeechBrain's four voice scores, the face blendshape mean/std and the rule face
reading. The words are the clip's scripted sentence run through RoBERTa, the
same text model the app uses (12 sentences, so 12 RoBERTa calls in total).

  * validation   (15 actors)  : settings are CHOSEN here.
  * fusion_train (12 actors)  : the chosen settings are CHECKED here. These
                                actors trained the learned voice+face head, but
                                no fusion weight was ever chosen on them, so
                                they are a second look at the weights only.
  * test         (15 actors)  : never loaded. load_features is only ever
                                asked for the two splits above.

Gold label: the CREMA-D multimodal human vote (fusion_gold); accuracy and macro
F1 count clips with one majority label, as in docs/FINAL_TEST_RESULTS.md.

Two fusion paths are checked, because the weights do different jobs in each:

  served   USE_LEARNED_HEADS=true (the default). Voice and face are combined by
           the trained head first, so the only weight that can change a label
           is text against voice+face. The conflict factors are not used.
  rules    USE_LEARNED_HEADS=false (the fallback). Voice, face and text each
           vote with their own weight, and the conflict factors apply.

Each clip is one fresh session (one turn), so smoothing never plays a part.

A change is only RECOMMENDED when, on validation, accuracy rises by at least
1 point and macro F1 does not fall, the actor bootstrap interval for the
accuracy gain stays above zero, and fusion_train moves the same way.

Usage (needs the CREMA-D feature cache and the RoBERTa model, so run it on the
laptop):

    python -m scripts.tune_fusion --root data/colab_crema_full
"""

import argparse
import contextlib
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import config  # noqa: E402

OUTPUT = Path("docs/evaluation/fusion_tuning.json")
SPLITS = ("validation", "fusion_train")
DEFAULTS = {"voice": config.FUSION_WEIGHT_VOICE, "face": config.FUSION_WEIGHT_FACE,
            "text": config.FUSION_WEIGHT_TEXT,
            "trusted": config.CONFLICT_TRUSTED_FACTOR,
            "doubted": config.CONFLICT_DOUBTED_FACTOR}

# Only the ratios between modality weights matter, so voice stays at its
# default and face and text move around it.
SERVED_GRID = {"voice": [DEFAULTS["voice"]], "face": [0.1, 0.2, 0.3, 0.4, 0.5],
               "text": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8],
               "trusted": [DEFAULTS["trusted"]], "doubted": [DEFAULTS["doubted"]]}
RULES_GRID = {"voice": [DEFAULTS["voice"]], "face": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
              "text": [0.0, 0.1, 0.2, 0.3, 0.45, 0.6],
              "trusted": [1.0, 1.25, 1.5, 2.0], "doubted": [0.25, 0.5, 0.75, 1.0]}

MIN_ACCURACY_GAIN = 0.01


def _quiet():
    """fuse() prints one line per call; keep the report readable."""
    return contextlib.redirect_stdout(io.StringIO())


def text_scores(sentences, cache_path: Path) -> dict:
    """RoBERTa results per sentence, the way the live path calls it."""
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing = [s for s in sentences if s not in cached]
    if missing:
        from src.core.model_registry import registry
        from src.text_emotion.analysis import analyze_text_emotion
        # The server loads models at startup; a script has to ask. Only
        # RoBERTa is needed here, so the other models are not loaded.
        if not registry.is_available("roberta"):
            registry._load_roberta()
        for sentence in missing:
            with _quiet():
                result = analyze_text_emotion(sentence, threshold=0.05)
            if not result:
                raise RuntimeError("RoBERTa returned nothing; is the model cached?")
            cached[sentence] = result
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached, indent=2))
    return {s: cached[s] for s in sentences}


def build_states(rows, x, metadata, roberta):
    """Per clip: (text, served voice, served face, rule voice, rule face)."""
    from src.core import crema_heads
    from src.streaming.unified_pipeline import build_text_state, build_voice_state

    heads = crema_heads._load()
    face_offset = heads["sad_offsets"]["face"]
    states = []
    for i, (row, meta) in enumerate(zip(rows, metadata)):
        text = build_text_state(row["reference_text"], roberta[row["reference_text"]])
        scores = meta["voice_scores"]
        label = max(scores, key=scores.get)
        with _quiet():
            served_voice = build_voice_state(label, scores[label], embedding=x["voice"][i],
                                             probabilities=scores)
        rule_voice = build_voice_state(label, scores[label], probabilities=scores)

        rule_face = meta["face_state"]
        served_face = None
        if rule_face is not None:
            # The same reading mediapipe_analyzer._apply_learned_head serves.
            reading = crema_heads._result(crema_heads._predict("face", x["face"][i]),
                                          face_offset)
            served_face = dict(rule_face, emotion=reading["emotion"],
                               confidence=reading["confidence"],
                               probabilities=reading["probabilities"],
                               head_raw_probabilities=reading["raw_probabilities"])
        states.append((text, served_voice, served_face, rule_voice, rule_face))
    return states


def predict(states, setting, path):
    from src.streaming.emotion_state_manager import EmotionStateManager

    predictions = []
    with _quiet():
        for text, served_voice, served_face, rule_voice, rule_face in states:
            manager = EmotionStateManager()
            manager.base_weights = {"voice": setting["voice"], "face": setting["face"],
                                    "text": setting["text"]}
            manager.conflict_trusted_factor = setting["trusted"]
            manager.conflict_doubted_factor = setting["doubted"]
            if path == "served":
                result = manager.fuse(text, served_voice, served_face)
            else:
                result = manager.fuse(text, rule_voice, rule_face)
            predictions.append(result["dominant_family"])
    return predictions


def _grid(spec):
    keys = list(spec)
    for values in itertools.product(*(spec[k] for k in keys)):
        yield dict(zip(keys, values))


def run_path(path, grid, data, summarize, bootstrap):
    rows_v, states_v = data["validation"]
    gold_v = [row["fusion_gold"] for row in rows_v]

    default_v = predict(states_v, DEFAULTS, path)
    base = summarize(gold_v, default_v)
    tried = []
    best, best_score, best_predictions = dict(DEFAULTS), None, default_v
    for setting in _grid(grid):
        labels = predict(states_v, setting, path)
        score = summarize(gold_v, labels)
        tried.append({"setting": setting, "accuracy": score["accuracy_unique"],
                      "macro_f1": score["macro_f1_unique"]})
        key = (score["accuracy_unique"], score["macro_f1_unique"])
        if best_score is None or key > best_score:
            best, best_score, best_predictions = setting, key, labels
    best_v = summarize(gold_v, best_predictions)

    rows_f, states_f = data["fusion_train"]
    gold_f = [row["fusion_gold"] for row in rows_f]
    default_f = summarize(gold_f, predict(states_f, DEFAULTS, path))
    best_f = summarize(gold_f, predict(states_f, best, path))

    interval = bootstrap(rows_v, "fusion_gold", default_v, best_predictions, draws=2000)

    def brief(s):
        return {"accuracy": s["accuracy_unique"], "macro_f1": s["macro_f1_unique"],
                "recall": s["recall_unique"]}

    gain_v = best_v["accuracy_unique"] - base["accuracy_unique"]
    gain_f = best_f["accuracy_unique"] - default_f["accuracy_unique"]
    reasons = []
    if gain_v < MIN_ACCURACY_GAIN:
        reasons.append(f"validation accuracy gain {gain_v:+.4f} is under {MIN_ACCURACY_GAIN}")
    if best_v["macro_f1_unique"] < base["macro_f1_unique"]:
        reasons.append("validation macro F1 falls")
    if interval["accuracy"]["ci95"][0] <= 0:
        reasons.append("actor bootstrap interval for the accuracy gain includes zero")
    if gain_f <= 0 or best_f["macro_f1_unique"] < default_f["macro_f1_unique"]:
        reasons.append("fusion_train does not move the same way")
    return {
        "path": path,
        "grid": grid,
        "settings_tried": len(tried),
        "default": {"setting": DEFAULTS, "validation": brief(base),
                    "fusion_train": brief(default_f)},
        "best_on_validation": {"setting": best, "validation": brief(best_v),
                               "fusion_train": brief(best_f)},
        "validation_bootstrap_best_minus_default": interval,
        "recommend_change": not reasons,
        "why_not": reasons,
        "all_settings": tried,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/colab_crema_full"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--text-cache", type=Path,
                        default=Path("data/fusion_tuning/roberta_sentences.json"))
    options = parser.parse_args()

    from training.final_candidate import load_features
    from training.final_evaluate import actor_bootstrap
    from training.regression_followup import summarize

    data, sentences = {}, set()
    for split in SPLITS:
        # One split at a time, by exact name: the locked test rows are never read.
        rows, x, metadata = load_features(options.root, lambda s, wanted=split: s == wanted)
        if not rows:
            raise SystemExit(f"No {split} rows under {options.root}")
        data[split] = (rows, x, metadata)
        sentences |= {row["reference_text"] for row in rows}
    roberta = text_scores(sorted(sentences), options.text_cache)
    for split in SPLITS:
        rows, x, metadata = data[split]
        data[split] = (rows, build_states(rows, x, metadata, roberta))
        print(f"{split}: {len(rows)} clips, {len({r['actor'] for r in rows})} actors", flush=True)

    # How much the scripted words pull towards each family. CREMA-D sentences
    # were written to carry no emotion, so this says how far the text weight
    # can be judged on this data at all.
    from src.streaming.emotion_state_manager import EmotionStateManager
    from src.streaming.unified_pipeline import build_text_state
    with _quiet():
        text_only = {s: EmotionStateManager().fuse(
            build_text_state(s, roberta[s]), None, None)["dominant_family"]
            for s in sorted(sentences)}

    report = {
        "purpose": "Check the fusion settings (flaw #11) on held-out CREMA-D actors",
        "root": str(options.root),
        "splits_used": list(SPLITS),
        "test_split_loaded": False,
        "selection_rule": {"chosen_on": "validation", "checked_on": "fusion_train",
                           "min_accuracy_gain": MIN_ACCURACY_GAIN,
                           "macro_f1": "must not fall",
                           "bootstrap": "accuracy gain 95% interval above 0 (2,000 actor resamples)"},
        "text_only_label_per_sentence": text_only,
        "roberta_results": roberta,
        "paths": {},
    }
    for path, grid in (("served", SERVED_GRID), ("rules", RULES_GRID)):
        print(f"Tuning {path} path ...", flush=True)
        report["paths"][path] = run_path(path, grid, data, summarize, actor_bootstrap)

    args_path = Path(options.output)
    args_path.parent.mkdir(parents=True, exist_ok=True)
    args_path.write_text(json.dumps(report, indent=2))
    for path, result in report["paths"].items():
        d, b = result["default"], result["best_on_validation"]
        print(f"\n[{path}] default {d['setting']}")
        print(f"  validation   acc {d['validation']['accuracy']:.4f}  F1 {d['validation']['macro_f1']:.4f}")
        print(f"  fusion_train acc {d['fusion_train']['accuracy']:.4f}  F1 {d['fusion_train']['macro_f1']:.4f}")
        print(f"[{path}] best on validation {b['setting']}")
        print(f"  validation   acc {b['validation']['accuracy']:.4f}  F1 {b['validation']['macro_f1']:.4f}")
        print(f"  fusion_train acc {b['fusion_train']['accuracy']:.4f}  F1 {b['fusion_train']['macro_f1']:.4f}")
        print(f"  bootstrap acc gain {result['validation_bootstrap_best_minus_default']['accuracy']}")
        print(f"  recommend change: {result['recommend_change']}  {result['why_not']}")
    print(f"\nText-only label per sentence: {text_only}")
    print(f"Report: {args_path}")


if __name__ == "__main__":
    main()
