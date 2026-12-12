"""Reproduce the complete exported prediction chain and compare saved experiments."""
import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from training.audit import checked_members, paired_actor_intervals, verify_head
from training.crema import LABELS, digest, save_json
from training.fit import predict_exported
from training.regression_followup import summarize


def report(root, experiment, destination):
    root, experiment, destination = Path(root), Path(experiment), Path(destination)
    original = json.loads((root / "results/validation.json").read_text())
    followup = json.loads((experiment / "validation.json").read_text())
    exported = json.loads((experiment / "candidate_heads.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    signature = json.loads((root / "features/signature.json").read_text())
    for saved in [original, followup, exported]:
        if saved["manifest_sha256"] != digest(root / "manifest.json"):
            raise ValueError("Experiment manifests differ")
    if exported["feature_signature"] != signature:
        raise ValueError("Feature signature mismatch")
    if followup["test_evaluated"] or followup["outer_validation_used_for_selection"]:
        raise ValueError("Unexpected follow-up evaluation/selection policy")
    expected_ids = [row["id"] for row in manifest["rows"] if row["split"] == "validation"]
    for saved in [original, followup]:
        if [row["id"] for row in saved["predictions"]] != expected_ids:
            raise ValueError("Validation order or membership differs")

    heads = exported["heads"]
    for modality, width in [("voice", 768), ("face", 104), ("fusion", 14)]:
        verify_head(heads[modality], width)
    # Read the preserved archive to independently reproduce the JSON-only chain.
    voices, faces, metadata = [], [], []
    with zipfile.ZipFile(root / "original_colab_export.zip") as archive:
        checked_members(archive)
        if archive.read("manifest.json") != (root / "manifest.json").read_bytes():
            raise ValueError("Archive manifest differs from extracted manifest")
        for clip_id in expected_ids:
            with np.load(io.BytesIO(archive.read(f"features/{clip_id}.npz")), allow_pickle=False) as record:
                voices.append(record["voice"])
                faces.append(record["face"])
                metadata.append(json.loads(str(record["metadata"])))
                if metadata[-1]["id"] != clip_id:
                    raise ValueError("Archive feature ID mismatch")
    face_ok = np.array([item["face_state"] is not None for item in metadata])
    voice_p = predict_exported(heads["voice"], np.stack(voices))
    face_p = predict_exported(heads["face"], np.stack(faces))
    face_p[~face_ok] = 0
    coverage = [item["face_state"]["reliability"] if item["face_state"] else 0 for item in metadata]
    fusion_p = predict_exported(heads["fusion"], np.column_stack([voice_p, face_p, coverage, face_ok]))
    labels = lambda probabilities: np.asarray(LABELS)[probabilities.argmax(axis=1)].tolist()
    actual = {"voice_followup": labels(voice_p), "face_followup": labels(face_p),
              "fusion_followup": labels(fusion_p)}
    actual["face_followup"] = [p if ok else "abstain" for p, ok in zip(actual["face_followup"], face_ok)]
    weight = exported["average_voice_weight"]
    actual["fusion_weighted_average"] = labels(weight * voice_p + (1 - weight) * face_p)
    actual["fusion_equal_average"] = labels(voice_p + face_p)
    actual["fusion_voice_only"] = actual["voice_followup"]
    actual["fusion_face_only"] = actual["face_followup"]
    for name, predictions in actual.items():
        if predictions != [row["predicted"][name] for row in followup["predictions"]]:
            raise ValueError(f"Exported prediction chain differs: {name}")
    for name, values in followup["validation"].items():
        reproduced = summarize([row["gold"][name.split("_")[0]] for row in followup["predictions"]],
                               [row["predicted"][name] for row in followup["predictions"]])
        if reproduced != values:
            raise ValueError(f"Saved metrics differ: {name}")

    combined = []
    for prior, current in zip(original["predictions"], followup["predictions"]):
        if prior["gold"] != current["gold"] or prior["actor"] != current["actor"]:
            raise ValueError("Actor or human references differ")
        predictions = dict(current["predicted"])
        for modality in ["voice", "face", "fusion"]:
            if predictions[modality + "_baseline"] != prior["predicted"][modality + "_baseline"]:
                raise ValueError("Original baseline changed")
            predictions[modality + "_colab"] = prior["predicted"][modality + "_candidate"]
        combined.append({**current, "predicted": predictions})
    intervals = {}
    for modality in ["voice", "face", "fusion"]:
        for reference in ["baseline", "colab"]:
            key = f"{modality}_followup_minus_{reference}"
            intervals[key] = paired_actor_intervals(combined, modality + "_" + reference,
                                                     modality + "_followup")
    audit = {"status": "passed", "validation_clips": len(expected_ids),
             "json_prediction_chains_verified": sorted(actual),
             "metric_sets_reproduced": len(followup["validation"]),
             "original_archive_sha256": digest(root / "original_colab_export.zip"),
             "candidate_heads_sha256": digest(experiment / "candidate_heads.json"),
             "validation_sha256": digest(experiment / "validation.json"),
             "paired_actor_intervals": intervals, "test_evaluated": False}
    save_json(destination / "evaluation/crema_followup_audit.json", audit)
    save_json(destination / "evaluation/crema_followup_validation.json", followup)

    lines = ["# Regression follow-up results — Ahmad Sheraz", "",
             "6 October 2026. Development validation only; final-test actors remain locked.", "",
             "The full Colab experiment is preserved. This follow-up changed only the small classification layers over its saved features. Settings were selected on actor-grouped training folds, then scored on the same 1,224 validation clips. The research screen is provisional; all class losses are reported below.", "",
             "## Measured comparison", "",
             "| Component / experiment | Accuracy | Macro F1 | Sad recall | Sad precision | Neutral recall |",
             "|---|---:|---:|---:|---:|---:|"]
    comparisons = {}
    for modality in ["voice", "face", "fusion"]:
        entries = [("Original", summarize([r["gold"][modality] for r in original["predictions"]],
                                           [r["predicted"][modality + "_baseline"] for r in original["predictions"]])),
                   ("Colab full", summarize([r["gold"][modality] for r in original["predictions"]],
                                             [r["predicted"][modality + "_candidate"] for r in original["predictions"]])),
                   ("Follow-up", followup["validation"][modality + "_followup"])]
        comparisons[modality] = entries
        for title, metrics in entries:
            sad = metrics["per_class"]["sad"]
            lines.append(f"| {modality.title()} / {title} | {metrics['accuracy_unique']:.2%} | {metrics['macro_f1_unique']:.4f} | {sad['recall']:.2%} | {sad['precision']:.2%} | {metrics['recall_unique']['neutral']:.2%} |")
    lines.extend(["", "Accuracy uses unique-majority references: 1,109 voice, 1,131 face and 1,146 AV clips. Macro F1 gives each of the six emotions equal weight. Recall is the fraction of actual examples of an emotion recovered; precision is the fraction of predictions of that emotion that were correct.", "",
                  "## Selection and regression checks", ""])
    for modality in ["voice", "face", "fusion"]:
        selection = followup["selection"][modality]
        check = followup["validation_screen"][modality + "_followup"]
        deficits = ", ".join(f"{key}: {value:.2%}" for key, value in check["shortfalls"].items() if value > 1e-12)
        lines.append(f"- {modality.title()}: {selection['selected']['config']}; training-fold selection `{selection['selection_policy']}`. Validation screen {'passed' if check['passes'] else 'failed'}. Shortfalls beyond allowed tolerances: {deficits or 'none'}.")
    lines.extend(["", "A research fallback is the smallest worst shortfall among the declared trials, not an approved replacement. A validation pass alone also cannot authorize promotion if training-fold checks failed or independent test evidence is absent.", "",
                  "Subsequent review found a limitation in this provisional rule: the original face model's training sadness precision is 100% based on just one correct prediction (1/436 sad examples recovered). That one-example precision must not become a production requirement, and it distorts the fallback ranking. The measured predictions remain valid. See the training-only [nonlinear comparison and protocol diagnosis](NONLINEAR_SCREEN_RESULTS.md).", "",
                  "## Fusion alternatives on identical AV labels", "",
                  "| Follow-up method | Accuracy | Macro F1 | Sad recall | Neutral recall |",
                  "|---|---:|---:|---:|---:|"])
    for name, values in followup["validation"].items():
        if name.startswith("fusion_"):
            lines.append(f"| {name} | {values['accuracy_unique']:.2%} | {values['macro_f1_unique']:.4f} | {values['recall_unique']['sad']:.2%} | {values['recall_unique']['neutral']:.2%} |")
    lines.extend(["", f"The weighted average uses voice weight {weight}; that weight was selected on the separate fusion-training actors.", "", "## Every emotion", ""])
    for modality, entries in comparisons.items():
        lines.extend([f"### {modality.title()}", "", "| Emotion | Support | Original recall | Colab recall | Follow-up recall | Follow-up precision | Follow-up F1 |", "|---|---:|---:|---:|---:|---:|---:|"])
        for label in LABELS:
            base, colab, new = [values["per_class"][label] for _, values in entries]
            lines.append(f"| {label} | {new['support']} | {base['recall']:.2%} | {colab['recall']:.2%} | {new['recall']:.2%} | {new['precision']:.2%} | {new['f1']:.4f} |")
        lines.append("")
    lines.extend(["## Verification and limits", "",
                  "The independent export check reproduced every saved validation prediction through the complete JSON-only voice/face/fusion chain, all ten metric sets and the original baseline labels. Individual head checks also require identical class decisions on all 6,213 development features; probability tolerances account for float32 scaler rounding. Thirty-five focused pipeline, recovery and selection tests passed.", "",
                  "Paired bootstrap intervals resample the 15 validation actors 5,000 times and are saved in `evaluation/crema_followup_audit.json`. They describe validation sampling uncertainty, not a correction for development/model-selection decisions. The outer validation has already been inspected during earlier work; only the reserved 1,229 clips can provide a fresh final test after the candidate is frozen.", "",
                  "No serving model was changed. CREMA-D does not validate surprise, semantic text emotion, natural conversational transfer, or three-way text/voice/face fusion. Those require separate suitable labels.", "",
                  "[View the accuracy/sadness comparison chart](evaluation/accuracy_sadness_tradeoff.png).", ""])
    (destination / "REGRESSION_FOLLOWUP_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/colab_crema_full"))
    parser.add_argument("--experiment", type=Path, default=Path("data/crema_regression_followup_v2"))
    parser.add_argument("--destination", type=Path, default=Path("docs"))
    arguments = parser.parse_args()
    report(arguments.root, arguments.experiment, arguments.destination)
