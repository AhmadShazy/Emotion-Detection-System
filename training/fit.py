"""Train small supervised heads and fusion; select only on validation actors."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.crema import LABELS, digest, save_json


def metrics(gold, predictions):
    if len(gold) != len(predictions) or not gold:
        raise ValueError("Metrics require equally sized nonempty references and predictions")
    unique = [i for i, labels in enumerate(gold) if len(labels) == 1]
    truth = [gold[i][0] for i in unique]
    predicted = [predictions[i] for i in unique]
    all_labels = LABELS + ["surprised", "abstain"]
    return {"examples": len(gold), "unique_majority_examples": len(unique),
            "ties": len(gold) - len(unique), "abstentions": predictions.count("abstain"),
            "top1_in_gold_set": float(np.mean([p in g for p, g in zip(predictions, gold)])),
            "accuracy_unique": float(accuracy_score(truth, predicted)),
            "macro_f1_unique": float(f1_score(truth, predicted, labels=LABELS, average="macro", zero_division=0)),
            "recall_unique": dict(zip(LABELS, recall_score(truth, predicted, labels=LABELS, average=None, zero_division=0).tolist())),
            "confusion_labels": all_labels,
            "confusion_matrix_unique": confusion_matrix(truth, predicted, labels=all_labels).tolist()}


def fit_head(x_train, y_train, x_validation, y_validation):
    if set(y_train) != set(LABELS):
        raise ValueError("Training partition does not contain all six emotion classes")
    trials, best = [], None
    for strength in [0.01, 0.1, 1.0, 10.0]:
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=strength, class_weight="balanced", max_iter=3000, random_state=20261002))
        model.fit(x_train, y_train)
        score = f1_score(y_validation, model.predict(x_validation), labels=LABELS,
                         average="macro", zero_division=0)
        trials.append({"C": strength, "validation_macro_f1": float(score)})
        if best is None or score > best[0]:
            best = (score, model, strength)
    return best[1], {"selected_C": best[2], "trials": trials}


def export_head(model):
    scaler, classifier = model.steps[0][1], model.steps[1][1]
    # JSON arrays avoid executable pickle files and can run with numpy on CPU.
    return {"format": "standard_scaler_multinomial_logistic_v1",
            "classes": classifier.classes_.tolist(), "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "coefficients": classifier.coef_.tolist(),
            "intercept": classifier.intercept_.tolist()}


def predict_exported(head, features):
    normalized = (np.asarray(features) - np.asarray(head["mean"])) / np.asarray(head["scale"])
    logits = normalized @ np.asarray(head["coefficients"]).T + np.asarray(head["intercept"])
    logits -= logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=-1, keepdims=True)


def fit(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    signature = json.loads((root / "features/signature.json").read_text())
    if signature["manifest_sha256"] != digest(root / "manifest.json"):
        raise ValueError("Feature cache and manifest differ")
    rows = [row for row in manifest["rows"] if row["split"] != "test"]
    voices, faces, metadata = [], [], []
    for row in rows:
        with np.load(root / "features" / (row["id"] + ".npz"), allow_pickle=False) as cached:
            voices.append(cached["voice"])
            faces.append(cached["face"])
            metadata.append(json.loads(str(cached["metadata"])))
        if metadata[-1]["id"] != row["id"]:
            raise ValueError("Feature/sample ID mismatch")
    x = {"voice": np.stack(voices), "face": np.stack(faces)}
    split = np.array([row["split"] for row in rows])
    face_ok = np.array([item["face_state"] is not None for item in metadata])
    available = {"voice": np.ones(len(rows), dtype=bool), "face": face_ok}
    models, choices, scores, heads = {}, {}, {}, {}
    validation = np.flatnonzero(split == "validation")
    for modality in ["voice", "face"]:
        gold = [row[modality + "_gold"] for row in rows]
        unambiguous = np.array([len(g) == 1 for g in gold]) & available[modality]
        train = np.flatnonzero((split == "train") & unambiguous)
        val = np.flatnonzero((split == "validation") & unambiguous)
        model, choice = fit_head(x[modality][train], [gold[i][0] for i in train],
                                 x[modality][val], [gold[i][0] for i in val])
        models[modality], choices[modality] = model, choice
        probabilities = model.predict_proba(x[modality])
        probabilities[~available[modality]] = 0
        scores[modality] = probabilities
        heads[modality] = export_head(model)
        if not np.allclose(predict_exported(heads[modality], x[modality]),
                           model.predict_proba(x[modality]), atol=1e-7):
            raise ValueError("Exported classifier predictions differ from training")
    # Head fitting actors and fusion fitting actors are disjoint. No in-sample stacking.
    coverage = np.array([m["face_state"]["reliability"] if m["face_state"] else 0 for m in metadata])
    fusion_x = np.column_stack([scores["voice"], scores["face"], coverage, face_ok.astype(float)])
    fusion_gold = [row["fusion_gold"] for row in rows]
    unique_fusion = np.array([len(g) == 1 for g in fusion_gold])
    train = np.flatnonzero((split == "fusion_train") & unique_fusion)
    val = np.flatnonzero((split == "validation") & unique_fusion)
    fusion, choices["fusion"] = fit_head(fusion_x[train], [fusion_gold[i][0] for i in train],
                                          fusion_x[val], [fusion_gold[i][0] for i in val])
    heads["fusion"] = export_head(fusion)
    if not np.allclose(predict_exported(heads["fusion"], fusion_x), fusion.predict_proba(fusion_x), atol=1e-7):
        raise ValueError("Exported fusion differs from training")
    report = {"stage": "validation_only", "dataset_revision": manifest["revision"],
              "manifest_sha256": digest(root / "manifest.json"), "per_actor": manifest["per_actor"],
              "fit_code_sha256": digest(__file__), "feature_signature": signature,
              "test_evaluated": False, "production_models_changed": False,
              "limitations": ["Six classes; no surprise", "Acted English; not conversational domain validation",
                  "No text or three-way fusion accuracy claim: sentence meaning lacks emotion references",
                  "Validation selected hyperparameters; gains need a locked independent test"],
              "selection": choices, "validation": {}, "predictions": []}
    predictions = {
        "voice_baseline": [m["voice_state"]["emotion"].lower() for m in metadata],
        "face_baseline": [m["face_state"]["emotion"].lower() if m["face_state"] else "abstain" for m in metadata],
        "fusion_baseline": [m["fusion_prediction"] for m in metadata],
        "voice_candidate": models["voice"].predict(x["voice"]).tolist(),
        "face_candidate": [p if ok else "abstain" for p, ok in zip(models["face"].predict(x["face"]), face_ok)],
        "fusion_candidate": fusion.predict(fusion_x).tolist(),
        "fusion_equal_average": np.asarray(LABELS)[((scores["voice"] + scores["face"]) / (1 + face_ok[:, None])).argmax(1)].tolist(),
    }
    # Compare AV fusion to each individual candidate on the SAME AV reference.
    predictions["fusion_voice_only"] = predictions["voice_candidate"]
    predictions["fusion_face_only"] = predictions["face_candidate"]
    for name, predicted in predictions.items():
        modality = name.split("_")[0]
        report["validation"][name] = metrics([rows[i][modality + "_gold"] for i in validation],
                                              [predicted[i] for i in validation])
    for i in validation:
        report["predictions"].append({"id": rows[i]["id"], "actor": rows[i]["actor"],
            "gold": {m: rows[i][m + "_gold"] for m in ["voice", "face", "fusion"]},
            "predicted": {name: predictions[name][i] for name in predictions}})
    save_json(root / "results/validation.json", report)
    save_json(root / "results/candidate_heads.json", {"status": "experimental_not_promoted",
        "labels": LABELS, "manifest_sha256": report["manifest_sha256"], "feature_signature": signature,
        "face_feature_names": json.loads((root / "features/face_feature_names.json").read_text()),
        "heads": heads})
    print(json.dumps({name: {key: value[key] for key in ["accuracy_unique", "macro_f1_unique", "examples"]}
                      for name, value in report["validation"].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/crema_pilot"))
    fit(parser.parse_args().root)
