"""Build and freeze the final candidate under the revised acceptance protocol (v2).

Why a v2 protocol: the v1 screen in training/regression_followup.py required the
sadness precision of a candidate never to fall below the original model's. For
the original face rules that precision is 1/1 = 100% (one sad prediction in
3,767 training clips), so the target had a denominator of one. v1 also protected
per-class *recall* only, which rewards a baseline that over-predicts one class
(the face rules call 94.5% of neutral clips neutral by calling most clips
neutral). v2 is written down here, in code, before the locked test is scored.
It was written after the v1 training-fold and validation results had been
viewed, so it is a post-hoc revision; the v1 results stay preserved and are
reported alongside.

Selection uses training actors only (actor-grouped 3-fold CV). The outer
validation actors are scored for the report but never used for a choice.
The locked test actors are not opened here.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from training.crema import LABELS, digest, save_json
from training.fit import export_head, predict_exported
from training.recovery import require_complete
from training.regression_followup import CONFIGURATIONS, estimator, summarize

SAD = LABELS.index("sad")
SAD_OFFSETS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
PROTOCOL_V2 = {
    "maximum_accuracy_drop": 0.01,
    "minimum_macro_f1_gain": 0.0,
    "maximum_other_class_f1_drop": 0.05,
    "maximum_sad_f1_drop": 0.0,
    "maximum_sad_recall_drop": 0.05,
    "precision_guard": {"minimum_reference_predictions": 30, "maximum_drop": 0.05},
}
OUTPUT = Path("data/crema_final_candidate")


def predicted_counts(metrics):
    matrix = np.asarray(metrics["confusion_matrix_unique"])
    return dict(zip(LABELS, matrix[:len(LABELS), :len(LABELS)].sum(axis=0).tolist()))


def screen_v2(candidate, baseline, protocol=PROTOCOL_V2):
    """Return shortfalls; a candidate passes when every shortfall is zero."""
    deficits = {
        "accuracy": max(0.0, baseline["accuracy_unique"] - protocol["maximum_accuracy_drop"]
                        - candidate["accuracy_unique"]),
        "macro_f1": max(0.0, baseline["macro_f1_unique"] + protocol["minimum_macro_f1_gain"]
                        - candidate["macro_f1_unique"]),
        "sad_recall": max(0.0, baseline["recall_unique"]["sad"] - protocol["maximum_sad_recall_drop"]
                          - candidate["recall_unique"]["sad"])}
    for label in LABELS:
        allowance = protocol["maximum_sad_f1_drop"] if label == "sad" else protocol["maximum_other_class_f1_drop"]
        deficits[label + "_f1"] = max(0.0, baseline["per_class"][label]["f1"] - allowance
                                      - candidate["per_class"][label]["f1"])
    guard, counts = protocol["precision_guard"], predicted_counts(baseline)
    skipped = []
    for label in LABELS:
        if counts[label] < guard["minimum_reference_predictions"]:
            skipped.append({"class": label, "reference_predictions": int(counts[label])})
            continue
        deficits[label + "_precision"] = max(0.0, baseline["per_class"][label]["precision"]
                                             - guard["maximum_drop"] - candidate["per_class"][label]["precision"])
    return {"passes": max(deficits.values()) < 1e-12, "worst_shortfall": max(deficits.values()),
            "shortfalls": deficits, "precision_guard_skipped": skipped}


def shift_sad(probabilities, offset):
    """Add a constant to the sad log-probability, then renormalize."""
    logits = np.log(np.clip(probabilities, 1e-12, 1.0))
    logits[:, SAD] += offset
    logits -= logits.max(axis=1, keepdims=True)
    shifted = np.exp(logits)
    return shifted / shifted.sum(axis=1, keepdims=True)


def labels_of(probabilities):
    return np.asarray(LABELS)[probabilities.argmax(axis=1)].tolist()


def cross_validate(x, y, actors, baseline_predictions, name, output):
    """Out-of-fold probabilities per configuration, then every declared sad offset."""
    y, actors = np.asarray(y), np.asarray(actors)
    gold = [[label] for label in y]
    baseline = summarize(gold, list(baseline_predictions))
    folds = list(GroupKFold(n_splits=3).split(x, y, groups=actors))
    trials, rejected = [], []
    for config in CONFIGURATIONS:
        started = time.perf_counter()
        oof = np.zeros((len(y), len(LABELS)))
        try:
            for train, held in folds:
                assert not set(actors[train]) & set(actors[held])
                model = estimator(config, y[train])
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model.fit(x[train], y[train])
                if list(model.classes_) != LABELS:
                    raise ValueError("Unexpected class order")
                oof[held] = model.predict_proba(x[held])
        except ConvergenceWarning as error:
            rejected.append({"config": config, "reason": str(error)})
            continue
        for offset in SAD_OFFSETS:
            result = summarize(gold, labels_of(shift_sad(oof, offset)))
            trials.append({"config": config, "sad_offset": offset, "metrics": result,
                           "screen": screen_v2(result, baseline)})
        print(f"{name} {config}: {time.perf_counter() - started:.0f}s", flush=True)
    passing = [t for t in trials if t["screen"]["passes"]]
    if passing:
        best = max(passing, key=lambda t: (t["metrics"]["macro_f1_unique"], -t["sad_offset"]))
        policy = "passes_protocol_v2"
    else:
        best = min(trials, key=lambda t: (t["screen"]["worst_shortfall"], -t["metrics"]["macro_f1_unique"]))
        policy = "research_fallback_not_approved"
    record = {"baseline": baseline, "trials": trials, "rejected": rejected,
              "selected": best, "selection_policy": policy, "passing_trials": len(passing)}
    save_json(output / f"{name}_cv.json", record)
    model = estimator(best["config"], y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    print(f"{name}: {policy}; {len(passing)}/{len(trials)} pass; selected {best['config']} "
          f"offset={best['sad_offset']} F1={best['metrics']['macro_f1_unique']:.4f} "
          f"sad recall={best['metrics']['recall_unique']['sad']:.4f}", flush=True)
    return model, record


def load_features(root, split_filter):
    manifest = json.loads((root / "manifest.json").read_text())
    rows = [row for row in manifest["rows"] if split_filter(row["split"])]
    voices, faces, metadata = [], [], []
    for row in rows:
        with np.load(root / "features" / (row["id"] + ".npz"), allow_pickle=False) as record:
            voices.append(record["voice"])
            faces.append(record["face"])
            metadata.append(json.loads(str(record["metadata"])))
        if metadata[-1]["id"] != row["id"]:
            raise ValueError("Feature/sample ID mismatch")
    return rows, {"voice": np.stack(voices), "face": np.stack(faces)}, metadata


def baselines(metadata):
    return {"voice": [m["voice_state"]["emotion"].lower() for m in metadata],
            "face": [m["face_state"]["emotion"].lower() if m["face_state"] else "abstain" for m in metadata],
            "fusion": [m["fusion_prediction"] for m in metadata]}


def candidate_predictions(frozen, x, metadata):
    """Apply a frozen candidate to cached features; shared by validation and test."""
    face_ok = np.array([m["face_state"] is not None for m in metadata])
    probabilities = {}
    for modality in ["voice", "face"]:
        probabilities[modality] = predict_exported(frozen["heads"][modality], x[modality])
        probabilities[modality][~face_ok if modality == "face" else np.zeros(len(face_ok), bool)] = 0
    coverage = np.array([m["face_state"]["reliability"] if m["face_state"] else 0 for m in metadata])
    fusion_x = np.column_stack([probabilities["voice"], probabilities["face"], coverage, face_ok.astype(float)])
    fusion = predict_exported(frozen["heads"]["fusion"], fusion_x)
    offsets = frozen["sad_offsets"]
    voice = labels_of(shift_sad(probabilities["voice"], offsets["voice"]))
    face = labels_of(shift_sad(np.where(face_ok[:, None], probabilities["face"], 1.0 / len(LABELS)),
                               offsets["face"]))
    face = [label if ok else "abstain" for label, ok in zip(face, face_ok)]
    return {"voice_candidate": voice, "face_candidate": face,
            "fusion_candidate": labels_of(shift_sad(fusion, offsets["fusion"]))}


def run(root, output=OUTPUT):
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError("Use a new output directory; preserve earlier experiments")
    output.mkdir(parents=True)
    plan = {"protocol": PROTOCOL_V2, "configurations": CONFIGURATIONS, "sad_offsets": SAD_OFFSETS,
            "folds": 3, "groups": "actor", "selection_data": "training actors only (fusion: fusion_train actors)",
            "outer_validation_used_for_selection": False, "test_evaluated": False,
            "post_hoc": "Protocol v2 was written after v1 training-fold and validation results were viewed",
            "source_sha256": digest(__file__), "manifest_sha256": digest(root / "manifest.json")}
    save_json(output / "plan.json", plan)
    require_complete(root)
    rows, x, metadata = load_features(root, lambda split: split != "test")
    actors = np.array([row["actor"] for row in rows])
    split = np.array([row["split"] for row in rows])
    face_ok = np.array([m["face_state"] is not None for m in metadata])
    base = baselines(metadata)
    heads, offsets, records, probabilities = {}, {}, {}, {}
    for modality in ["voice", "face"]:
        gold = [row[modality + "_gold"] for row in rows]
        usable = np.ones(len(rows), bool) if modality == "voice" else face_ok
        index = np.flatnonzero((split == "train") & usable & np.array([len(g) == 1 for g in gold]))
        model, records[modality] = cross_validate(x[modality][index], [gold[i][0] for i in index],
            actors[index], [base[modality][i] for i in index], modality, output)
        heads[modality] = export_head(model)
        offsets[modality] = records[modality]["selected"]["sad_offset"]
        probabilities[modality] = model.predict_proba(x[modality])
    probabilities["face"][~face_ok] = 0
    coverage = np.array([m["face_state"]["reliability"] if m["face_state"] else 0 for m in metadata])
    fusion_x = np.column_stack([probabilities["voice"], probabilities["face"], coverage, face_ok.astype(float)])
    fusion_gold = [row["fusion_gold"] for row in rows]
    index = np.flatnonzero((split == "fusion_train") & np.array([len(g) == 1 for g in fusion_gold]))
    model, records["fusion"] = cross_validate(fusion_x[index], [fusion_gold[i][0] for i in index],
        actors[index], [base["fusion"][i] for i in index], "fusion", output)
    heads["fusion"] = export_head(model)
    offsets["fusion"] = records["fusion"]["selected"]["sad_offset"]
    frozen = {"status": "frozen_for_final_test_not_promoted", "labels": LABELS, "heads": heads,
              "sad_offsets": offsets, "protocol": PROTOCOL_V2,
              "selection": {m: {"config": records[m]["selected"]["config"],
                                "sad_offset": offsets[m], "policy": records[m]["selection_policy"]}
                            for m in records},
              "feature_signature": json.loads((root / "features/signature.json").read_text()),
              "manifest_sha256": plan["manifest_sha256"], "source_sha256": plan["source_sha256"]}
    predicted = candidate_predictions(frozen, x, metadata)
    predicted.update({m + "_baseline": base[m] for m in base})
    validation = np.flatnonzero(split == "validation")
    results = {name: summarize([rows[i][name.split("_")[0] + "_gold"] for i in validation],
                               [labels[i] for i in validation]) for name, labels in predicted.items()}
    report = {"stage": "validation_report_only", "results": results,
              "screen_v2": {m: screen_v2(results[m + "_candidate"], results[m + "_baseline"])
                            for m in ["voice", "face", "fusion"]},
              "selection": frozen["selection"], "outer_validation_used_for_selection": False,
              "caveat": "Validation actors were inspected in earlier work; only the locked test is fresh"}
    save_json(output / "validation.json", report)
    save_json(output / "frozen.json", frozen)
    frozen_hash = digest(output / "frozen.json")
    save_json(output / "frozen.sha256.json", {"frozen_sha256": frozen_hash})
    print(json.dumps({name: {"accuracy": r["accuracy_unique"], "macro_f1": r["macro_f1_unique"],
                             "sad_recall": r["recall_unique"]["sad"]} for name, r in results.items()}, indent=2))
    print("Frozen candidate SHA256:", frozen_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/colab_crema_full"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    with threadpool_limits(limits=2):
        run(options.root, options.output)
