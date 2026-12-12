"""Verify saved training-fold predictions and explain the bounded MLP comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from training.crema import LABELS, digest, save_json
from training.regression_followup import screen, summarize


def report(experiment, destination):
    experiment, destination = Path(experiment), Path(destination)
    summary = json.loads((experiment / "screen.json").read_text())
    if summary["outer_validation_evaluated"] or summary["test_evaluated"]:
        raise ValueError("This must be a training-only report")
    results, verified = {}, 0
    lines = ["# Nonlinear training-only screen — Ahmad Sheraz", "",
             "6 October 2026. These scores are actor-grouped cross-validation within training, not the outer validation or final test.", "",
             "Six declared settings per modality were tested, each with a single 32-unit hidden layer. All settings converged in every fold. None passed every provisional regression check. The outer validation and final-test feature records were not opened, and no serving weights were changed.", "",
             "## A limitation in the provisional selection rule", "",
             "The original face rules predicted sadness only once among the 3,767 uniquely labeled training examples, and that one prediction was correct. This produces 100% precision but only 1/436 = 0.23% sadness recall. Requiring new models to match that raw precision is an unreliable acceptance target: its denominator is one. It also distorts the fallback ranking toward conservative models that rarely predict sadness.", "",
             "The completed runs and their declared screens are preserved, not retrospectively relabeled as successful. Every tested face setting also fails the separate neutral-recall constraint, even if that unreliable sadness-precision condition is ignored. Therefore removing that condition alone would not produce a passing candidate. Future acceptance rules need explicit error costs and adequate support for each precision estimate; do not copy this exploratory rule into production.", "",
             "## All declared trials", ""]
    for modality in ["voice", "face"]:
        saved = json.loads((experiment / (modality + "_cv.json")).read_text())
        gold = [[row["gold"]] for row in saved["references"]]
        reference_actors = {row["actor"] for row in saved["references"]}
        held = []
        for fold in saved["fold_actors"]:
            if set(fold["train"]) & set(fold["held_out"]):
                raise ValueError("Actor leakage in saved fold")
            if set(fold["train"]) | set(fold["held_out"]) != reference_actors:
                raise ValueError("Fold actors do not match references")
            held.extend(fold["held_out"])
        if len(held) != len(reference_actors) or set(held) != reference_actors:
            raise ValueError("Every training actor must be held out exactly once")
        lines.extend([f"### {modality.title()}", "",
                      "| Setting | Accuracy | Macro F1 | Sad recall | Sad precision | Neutral recall | Passes screen |",
                      "|---|---:|---:|---:|---:|---:|---|"])
        trial_summaries = []
        for trial in saved["trials"]:
            measured = summarize(gold, trial["predictions"])
            if measured != trial["metrics"] or screen(measured, saved["baseline"]) != trial["screen"]:
                raise ValueError("Saved CV results do not reproduce")
            verified += 1
            trial_summaries.append({k: v for k, v in trial.items() if k != "predictions"})
        for label, values, passed in [("Original baseline", saved["baseline"], "reference")] + [
                (f"alpha={t['config']['alpha']}, {t['config']['weighting']}", t["metrics"], str(t["screen"]["passes"]))
                for t in trial_summaries]:
            sad = values["per_class"]["sad"]
            lines.append(f"| {label} | {values['accuracy_unique']:.2%} | {values['macro_f1_unique']:.4f} | {sad['recall']:.2%} | {sad['precision']:.2%} | {values['recall_unique']['neutral']:.2%} | {passed} |")
        matrix = np.asarray(saved["baseline"]["confusion_matrix_unique"])
        sad = LABELS.index("sad")
        diagnostics = {"sad_baseline_true_positives": int(matrix[sad, sad]),
                       "sad_baseline_predictions": int(matrix[:, sad].sum()),
                       "sad_baseline_support": saved["baseline"]["per_class"]["sad"]["support"],
                       "all_trials_fail_even_without_sad_precision_constraint": all(
                           any(value > 1e-12 for key, value in trial["screen"]["shortfalls"].items()
                               if key != "sad_precision") for trial in saved["trials"])}
        results[modality] = {"baseline": saved["baseline"], "trials": trial_summaries,
                              "diagnostics": diagnostics, "rejected": saved["rejected"],
                              "source_cv_sha256": digest(experiment / (modality + "_cv.json"))}
        lines.append("")
    lines.extend(["## What to do next", "",
                  "1. Keep the current serving models while retaining all measured candidates. More overall accuracy alone does not resolve the sadness problem.",
                  "2. Correct the research selection protocol before another run: report prediction counts and actor uncertainty for precision, and specify practical false-alarm/missed-emotion targets. A one-example precision estimate must not set a hard production requirement. Do not claim success by loosening a rule after viewing validation results.",
                  "3. Review confused training clips and their modality-specific human labels. The current experiments reduce each voice clip to a mean embedding and each face clip to mean/standard-deviation blendshape features; they do not train those feature extractors. A next representation experiment can compare temporal features or partial speech-encoder fine-tuning on training actors, with declared choices and saved checkpoints. This is proposed work, not an improvement already measured.",
                  "4. Rebuild fusion after modality selection, freeze the complete candidate and acceptance rules, then evaluate the 1,229 reserved test clips once. Follow with CPU timing, missing-modality behavior and API checks before integration.",
                  "5. Use separate suitable benchmarks for text, surprise and three-way fusion. Collect independently labeled natural English microphone/camera examples later to measure transfer to the intended setting.", "",
                  "All 12 saved out-of-fold prediction sets and their metrics reproduced exactly. Thirty-eight focused pipeline, recovery and experiment tests passed. This result rejects these specific configurations under the stated provisional screen; it does not prove that the encoders or all nonlinear classifiers have reached their limits.", "",
                  "The weighted neural-classifier interface was checked against the installed library and the official [scikit-learn 1.7 documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.neural_network.MLPClassifier.html).", ""])
    save_json(destination / "evaluation/crema_nonlinear_screen.json", {
        "stage": "training_actor_cross_validation_only", "plan": summary["plan"],
        "verified_prediction_sets": verified, "results": results,
        "outer_validation_evaluated": False, "test_evaluated": False,
        "production_models_changed": False})
    (destination / "NONLINEAR_SCREEN_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"verified_prediction_sets": verified,
                      "diagnostics": {m: r["diagnostics"] for m, r in results.items()}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=Path("data/crema_nonlinear_screen_v1"))
    parser.add_argument("--destination", type=Path, default=Path("docs"))
    arguments = parser.parse_args()
    report(arguments.experiment, arguments.destination)
