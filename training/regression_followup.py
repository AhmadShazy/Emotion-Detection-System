"""Actor-grouped research selection using the audited frozen-feature cache."""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from training.crema import LABELS, digest, save_json
from training.fit import export_head, metrics, predict_exported
from training.recovery import require_complete

CONFIGURATIONS = [{"C": strength, "weighting": weighting}
                  for strength in [0.01, 0.1, 1.0]
                  for weighting in ["none", "balanced", "sqrt_balanced_sad_1.5"]]
SCREEN = {"maximum_accuracy_drop": 0.01, "maximum_other_class_recall_drop": 0.05,
          "maximum_sad_recall_drop": 0.0, "maximum_sad_precision_drop": 0.0,
          "minimum_macro_f1_gain": 0.0}


def summarize(gold, predictions):
    result = metrics(gold, list(predictions))
    unique = [i for i, labels in enumerate(gold) if len(labels) == 1]
    precision, recall, f1, support = precision_recall_fscore_support(
        [gold[i][0] for i in unique], [predictions[i] for i in unique],
        labels=LABELS, zero_division=0)
    result["per_class"] = {label: {"precision": float(p), "recall": float(r),
                                   "f1": float(f), "support": int(n)}
                           for label, p, r, f, n in zip(LABELS, precision, recall, f1, support)}
    return result


def screen(candidate, baseline):
    deficits = {
        "accuracy": max(0.0, baseline["accuracy_unique"] - SCREEN["maximum_accuracy_drop"]
                        - candidate["accuracy_unique"]),
        "macro_f1": max(0.0, baseline["macro_f1_unique"] - candidate["macro_f1_unique"]),
        "sad_precision": max(0.0, baseline["per_class"]["sad"]["precision"]
                             - candidate["per_class"]["sad"]["precision"])}
    for label in LABELS:
        allowance = 0.0 if label == "sad" else SCREEN["maximum_other_class_recall_drop"]
        deficits[label + "_recall"] = max(0.0, baseline["recall_unique"][label] - allowance
                                           - candidate["recall_unique"][label])
    return {"passes": max(deficits.values()) < 1e-12,
            "worst_shortfall": max(deficits.values()), "shortfalls": deficits}


def class_weights(labels, choice):
    if choice == "none":
        return None
    if choice == "balanced":
        return "balanced"
    if choice != "sqrt_balanced_sad_1.5":
        raise ValueError(f"Unknown weighting: {choice}")
    counts = np.array([np.count_nonzero(labels == label) for label in LABELS])
    if np.any(counts == 0):
        raise ValueError("Every fitting fold must contain all six classes")
    weights = np.sqrt(len(labels) / (len(LABELS) * counts))
    weights[LABELS.index("sad")] *= 1.5
    weights /= np.dot(counts, weights) / len(labels)
    return dict(zip(LABELS, weights.tolist()))


def estimator(config, labels):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=config["C"], class_weight=class_weights(labels, config["weighting"]),
        max_iter=3000, random_state=20261002))


def choose_trial(trials):
    passing = [trial for trial in trials if trial["screen"]["passes"]]
    if passing:
        return max(passing, key=lambda t: t["metrics"]["macro_f1_unique"]), "passing_macro_f1"
    return min(trials, key=lambda t: (t["screen"]["worst_shortfall"],
                                     -t["metrics"]["macro_f1_unique"])), "research_fallback_not_approved"


def verify_export(model, head, features):
    """Allow float32 scaler rounding, while requiring identical predicted classes."""
    expected = model.predict_proba(features)
    actual = predict_exported(head, features)
    # StandardScaler rounds float32 inputs in place; the JSON path uses float64.
    # Match the original fitter's explicit tolerances, and also check decisions.
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(head["classes"], model.classes_)
    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
    return {"examples": len(features), "rtol": 1e-5, "atol": 1e-7,
            "maximum_probability_difference": float(np.max(np.abs(actual - expected))),
            "class_disagreements": 0}


def resume_plan(previous, plan):
    """Only reuse a declared CV run that stopped before outer-validation scoring."""
    previous = Path(previous)
    saved = json.loads((previous / "plan.json").read_text())
    for key in ["configurations", "screen", "folds", "groups", "manifest_sha256",
                "outer_validation_used_for_selection", "test_evaluated"]:
        if saved[key] != plan[key]:
            raise ValueError(f"Cannot resume a different experiment: {key}")
    if (previous / "validation.json").exists():
        raise ValueError("CV resume requires an interrupted run without validation results")
    return {"directory": str(previous.resolve()), "plan_sha256": digest(previous / "plan.json"),
            "original_source_sha256": saved["source_sha256"],
            "cv_sha256": {p.name: digest(p) for p in previous.glob("*_cv.json")}}


def select_head(x, y, actors, baseline_predictions, name, output, resume=None):
    """Receives fitting actors only; outer validation cannot affect selection."""
    y, actors = np.asarray(y), np.asarray(actors)
    gold = [[label] for label in y]
    baseline = summarize(gold, baseline_predictions)
    folds = list(GroupKFold(n_splits=3).split(x, y, groups=actors))
    fold_actors = []
    for train, held in folds:
        assert not set(actors[train]) & set(actors[held])
        if set(y[train]) != set(LABELS):
            raise ValueError("A grouped fitting fold is missing an emotion class")
        fold_actors.append({"train": sorted(set(actors[train])), "held_out": sorted(set(actors[held]))})
    trials, rejected = [], []
    cached_path = Path(resume) / (name + "_cv.json") if resume else None
    if cached_path is not None and cached_path.exists():
        cached = json.loads(cached_path.read_text())
        if cached["baseline"] != baseline or cached["fold_actors"] != fold_actors:
            raise ValueError("Cached CV references or actor folds do not match")
        trials, rejected = cached["trials"], cached["rejected"]
        seen = []
        for trial in trials + rejected:
            if trial["config"] not in CONFIGURATIONS or trial["config"] in seen:
                raise ValueError("Unexpected or duplicate cached CV configuration")
            seen.append(trial["config"])
        for trial in trials:
            if trial["screen"] != screen(trial["metrics"], baseline):
                raise ValueError("Cached CV screen does not reproduce")
        print(f"{name}: reusing {len(trials)} completed CV trials with matching actors and references", flush=True)
    for config in CONFIGURATIONS:
        if any(trial["config"] == config for trial in trials + rejected):
            continue
        started = time.perf_counter()
        predicted = np.empty(len(y), dtype=object)
        try:
            for train, held in folds:
                model = estimator(config, y[train])
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model.fit(x[train], y[train])
                predicted[held] = model.predict(x[held])
        except ConvergenceWarning as error:
            rejected.append({"config": config, "reason": str(error)})
            print(name, config, "rejected: did not converge", flush=True)
            continue
        result = summarize(gold, predicted.tolist())
        trial = {"config": config, "metrics": result, "screen": screen(result, baseline),
                 "seconds": time.perf_counter() - started}
        trials.append(trial)
        save_json(output / (name + "_cv.json"), {"baseline": baseline, "fold_actors": fold_actors,
                                                  "trials": trials, "rejected": rejected})
        print(f"{name} {config}: CV F1={result['macro_f1_unique']:.4f}; "
              f"sad recall={result['recall_unique']['sad']:.4f}; "
              f"screen={trial['screen']['passes']}", flush=True)
    save_json(output / (name + "_cv.json"), {"baseline": baseline, "fold_actors": fold_actors,
                                            "trials": trials, "rejected": rejected})
    if not trials:
        raise RuntimeError(f"No converged {name} configuration")
    best, policy = choose_trial(trials)
    model = estimator(best["config"], y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    return model, {"selected": best, "selection_policy": policy, "baseline": baseline,
                   "fold_actors": fold_actors, "trials": trials, "rejected": rejected}


def run(root, output, resume=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError("Use a new output directory; preserve earlier experiments")
    output.mkdir(parents=True)
    # Save choices before fitting, so the declared search is independently reviewable.
    plan = {"configurations": CONFIGURATIONS, "screen": SCREEN,
        "folds": 3, "groups": "actor", "outer_validation_used_for_selection": False,
        "test_evaluated": False, "source_sha256": digest(__file__),
        "manifest_sha256": digest(root / "manifest.json")}
    if resume:
        plan["resumed_cv"] = resume_plan(resume, plan)
    save_json(output / "plan.json", plan)
    require_complete(root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = [row for row in manifest["rows"] if row["split"] != "test"]
    voices, faces, metadata = [], [], []
    for row in rows:
        with np.load(root / "features" / (row["id"] + ".npz"), allow_pickle=False) as record:
            voices.append(record["voice"])
            faces.append(record["face"])
            metadata.append(json.loads(str(record["metadata"])))
    x = {"voice": np.stack(voices), "face": np.stack(faces)}
    actors = np.array([row["actor"] for row in rows])
    split = np.array([row["split"] for row in rows])
    face_ok = np.array([item["face_state"] is not None for item in metadata])
    baseline = {
        "voice": [item["voice_state"]["emotion"].lower() for item in metadata],
        "face": [item["face_state"]["emotion"].lower() if item["face_state"] else "abstain" for item in metadata],
        "fusion": [item["fusion_prediction"] for item in metadata]}
    heads, selections, probabilities, predicted, export_checks = {}, {}, {}, {}, {}
    for modality in ["voice", "face"]:
        gold = [row[modality + "_gold"] for row in rows]
        usable = np.ones(len(rows), dtype=bool) if modality == "voice" else face_ok
        indices = np.flatnonzero((split == "train") & usable & np.array([len(g) == 1 for g in gold]))
        model, selections[modality] = select_head(x[modality][indices], [gold[i][0] for i in indices],
            actors[indices], [baseline[modality][i] for i in indices], modality, output, resume)
        heads[modality] = export_head(model)
        probabilities[modality] = model.predict_proba(x[modality])
        export_checks[modality] = verify_export(model, heads[modality], x[modality])
        probabilities[modality][~usable] = 0
        predicted[modality + "_followup"] = [LABELS[int(p.argmax())] if ok else "abstain"
                                              for p, ok in zip(probabilities[modality], usable)]
    coverage = np.array([item["face_state"]["reliability"] if item["face_state"] else 0 for item in metadata])
    fusion_x = np.column_stack([probabilities["voice"], probabilities["face"], coverage, face_ok.astype(float)])
    fusion_gold = [row["fusion_gold"] for row in rows]
    indices = np.flatnonzero((split == "fusion_train") & np.array([len(g) == 1 for g in fusion_gold]))
    model, selections["fusion"] = select_head(fusion_x[indices], [fusion_gold[i][0] for i in indices],
        actors[indices], [baseline["fusion"][i] for i in indices], "fusion", output, resume)
    heads["fusion"] = export_head(model)
    export_checks["fusion"] = verify_export(model, heads["fusion"], fusion_x)
    predicted["fusion_followup"] = model.predict(fusion_x).tolist()
    averages, average_trials = {}, []
    for voice_weight in [0.25, 0.5, 0.75]:
        scores = voice_weight * probabilities["voice"] + (1 - voice_weight) * probabilities["face"]
        labels = np.asarray(LABELS)[scores.argmax(1)].tolist()
        result = summarize([fusion_gold[i] for i in indices], [labels[i] for i in indices])
        reference = summarize([fusion_gold[i] for i in indices], [baseline["fusion"][i] for i in indices])
        average_trials.append({"config": {"voice_weight": voice_weight}, "metrics": result,
                               "screen": screen(result, reference)})
        averages[voice_weight] = labels
    selected_average, average_policy = choose_trial(average_trials)
    selections["average"] = {"selected": selected_average, "selection_policy": average_policy,
                              "trials": average_trials, "selection_split": "fusion_train"}
    predicted["fusion_weighted_average"] = averages[selected_average["config"]["voice_weight"]]
    predicted["fusion_equal_average"] = averages[0.5]
    predicted["fusion_voice_only"] = predicted["voice_followup"]
    predicted["fusion_face_only"] = predicted["face_followup"]
    for modality in baseline:
        predicted[modality + "_baseline"] = baseline[modality]
    validation = np.flatnonzero(split == "validation")
    results = {name: summarize([rows[i][name.split("_")[0] + "_gold"] for i in validation],
                               [labels[i] for i in validation]) for name, labels in predicted.items()}
    report = {"stage": "research_followup_validation", "selection": selections, "validation": results,
        "export_checks": export_checks, "plan": plan,
        "validation_screen": {name: screen(values, results[name.split("_")[0] + "_baseline"])
                              for name, values in results.items() if not name.endswith("_baseline")},
        "screen_policy": SCREEN, "test_evaluated": False, "production_models_changed": False,
        "outer_validation_used_for_selection": False,
        "caveat": "Outer validation was previously used during development; independent test remains required",
        "manifest_sha256": digest(root / "manifest.json"), "source_sha256": digest(__file__),
        "predictions": [{"id": rows[i]["id"], "actor": rows[i]["actor"],
            "gold": {m: rows[i][m + "_gold"] for m in ["voice", "face", "fusion"]},
            "predicted": {name: labels[i] for name, labels in predicted.items()}} for i in validation]}
    save_json(output / "validation.json", report)
    save_json(output / "candidate_heads.json", {"status": "experimental_not_promoted", "labels": LABELS,
        "heads": heads, "selection": {m: selections[m]["selected"]["config"] for m in ["voice", "face", "fusion"]},
        "manifest_sha256": report["manifest_sha256"],
        "feature_signature": json.loads((root / "features/signature.json").read_text()),
        "average_voice_weight": selected_average["config"]["voice_weight"]})
    print(json.dumps({name: {"accuracy": values["accuracy_unique"], "macro_f1": values["macro_f1_unique"],
                            "sad_recall": values["recall_unique"]["sad"]} for name, values in results.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/colab_crema_full"))
    parser.add_argument("--output", type=Path, default=Path("data/crema_regression_followup_v1"))
    parser.add_argument("--resume-cv", type=Path, help="Reuse completed CV trials from an interrupted identical experiment")
    options = parser.parse_args()
    with threadpool_limits(limits=2):
        run(options.root, options.output, options.resume_cv)
