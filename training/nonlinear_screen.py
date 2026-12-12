"""A declared training-actor-only MLP comparison; never evaluates test or validation."""
import argparse
import io
import json
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from training.audit import checked_members
from training.crema import LABELS, digest, save_json
from training import regression_followup as linear

CONFIGURATIONS = [{"alpha": alpha, "weighting": weighting}
                  for alpha in [1.0, 10.0]
                  for weighting in ["none", "balanced", "sqrt_balanced_sad_1.5"]]
ARCHITECTURE = {"hidden_layer_sizes": [32], "activation": "relu", "solver": "adam",
                "learning_rate_init": 0.001, "batch_size": 128, "max_iter": 600,
                "random_state": 20261006, "early_stopping": False,
                "tol": 1e-4, "n_iter_no_change": 10}


def load_training(root):
    """Deliberately never open a feature record from another partition."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = [row for row in manifest["rows"] if row["split"] == "train"]
    values = {modality: {"x": [], "y": [], "actors": [], "ids": [], "baseline": []}
              for modality in ["voice", "face"]}
    with zipfile.ZipFile(root / "original_colab_export.zip") as archive:
        checked_members(archive)
        if archive.read("manifest.json") != (root / "manifest.json").read_bytes():
            raise ValueError("Archive and trusted manifest differ")
        for row in rows:
            with np.load(io.BytesIO(archive.read(f"features/{row['id']}.npz")), allow_pickle=False) as record:
                metadata = json.loads(str(record["metadata"]))
                if metadata["id"] != row["id"]:
                    raise ValueError("Feature ID mismatch")
                for modality, width in [("voice", 768), ("face", 104)]:
                    gold = row[modality + "_gold"]
                    state = metadata[modality + "_state"]
                    if len(gold) != 1 or state is None:
                        continue
                    features = np.asarray(record[modality], dtype=np.float64)
                    if features.shape != (width,) or not np.isfinite(features).all():
                        raise ValueError("Invalid training features")
                    part = values[modality]
                    part["x"].append(features)
                    part["y"].append(gold[0])
                    part["actors"].append(row["actor"])
                    part["ids"].append(row["id"])
                    part["baseline"].append(state["emotion"].lower())
    for part in values.values():
        for key in ["x", "y", "actors"]:
            part[key] = np.asarray(part[key])
    return values


def fit_model(x, y, config):
    model = make_pipeline(StandardScaler(), MLPClassifier(alpha=config["alpha"], **ARCHITECTURE))
    weighting = linear.class_weights(y, config["weighting"])
    weights = None if weighting is None else compute_sample_weight(weighting, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y, mlpclassifier__sample_weight=weights)
    return model


def evaluate_training(part, modality, output):
    x, y, actors = part["x"], part["y"], part["actors"]
    gold = [[label] for label in y]
    baseline = linear.summarize(gold, part["baseline"])
    folds = list(GroupKFold(n_splits=3).split(x, y, groups=actors))
    fold_actors = []
    for fitting, held in folds:
        if set(actors[fitting]) & set(actors[held]) or set(y[fitting]) != set(LABELS):
            raise ValueError("Invalid actor-grouped fold")
        fold_actors.append({"train": sorted(set(actors[fitting])), "held_out": sorted(set(actors[held]))})
    result = {"examples": len(y), "actors": len(set(actors)), "baseline": baseline,
              "fold_actors": fold_actors, "trials": [], "rejected": [],
              "references": [{"id": clip, "actor": str(actor), "gold": label}
                             for clip, actor, label in zip(part["ids"], actors, y)]}
    for config in CONFIGURATIONS:
        started = time.perf_counter()
        predictions = np.empty(len(y), dtype=object)
        iterations = []
        try:
            for fitting, held in folds:
                model = fit_model(x[fitting], y[fitting], config)
                predictions[held] = model.predict(x[held])
                iterations.append(int(model[-1].n_iter_))
        except ConvergenceWarning as error:
            result["rejected"].append({"config": config, "reason": str(error)})
            print(f"{modality} {config}: rejected (iteration limit)", flush=True)
        else:
            metrics = linear.summarize(gold, predictions.tolist())
            check = linear.screen(metrics, baseline)
            result["trials"].append({"config": config, "metrics": metrics, "screen": check,
                                     "predictions": predictions.tolist(), "iterations": iterations,
                                     "seconds": time.perf_counter() - started})
            print(f"{modality} {config}: CV accuracy={metrics['accuracy_unique']:.4f}; "
                  f"F1={metrics['macro_f1_unique']:.4f}; sad recall={metrics['recall_unique']['sad']:.4f}; "
                  f"screen={check['passes']}", flush=True)
        save_json(output / (modality + "_cv.json"), result)
    if result["trials"]:
        selected, policy = linear.choose_trial(result["trials"])
        result["selected"] = {k: v for k, v in selected.items() if k != "predictions"}
        result["selection_policy"] = policy
    else:
        result["selection_policy"] = "no_converged_trial"
    result["passing_configurations"] = [trial["config"] for trial in result["trials"] if trial["screen"]["passes"]]
    save_json(output / (modality + "_cv.json"), result)
    return {k: v for k, v in result.items() if k not in ["trials", "references", "fold_actors"]}


def run(root, output):
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError("Use a new output directory; preserve earlier experiments")
    output.mkdir(parents=True)
    plan = {"configurations": CONFIGURATIONS, "architecture": ARCHITECTURE,
            "screen": linear.SCREEN, "folds": 3, "groups": "actor",
            "outer_validation_evaluated": False, "test_evaluated": False,
            "source_sha256": digest(__file__), "selection_source_sha256": digest(linear.__file__),
            "manifest_sha256": digest(root / "manifest.json"),
            "archive_sha256": digest(root / "original_colab_export.zip"),
            "sklearn_version": sklearn.__version__, "numpy_version": np.__version__}
    save_json(output / "plan.json", plan)
    parts = load_training(root)
    results = {modality: evaluate_training(part, modality, output) for modality, part in parts.items()}
    save_json(output / "screen.json", {"stage": "training_actor_cross_validation_only",
        "plan": plan, "results": results, "production_models_changed": False,
        "outer_validation_evaluated": False, "test_evaluated": False})
    print(json.dumps({m: {"policy": r["selection_policy"], "passing": r["passing_configurations"]}
                      for m, r in results.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/colab_crema_full"))
    parser.add_argument("--output", type=Path, default=Path("data/crema_nonlinear_screen_v1"))
    arguments = parser.parse_args()
    with threadpool_limits(limits=2):
        run(arguments.root, arguments.output)
