"""Verify a Colab export, reproduce its scores, and preserve it for further work."""
import argparse
import hashlib
import io
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

from training.crema import LABELS, actor_splits, digest, save_json
from training.fit import metrics, predict_exported


def checked_members(archive):
    """Accept only the data-only files emitted by our notebook export cell."""
    fixed = {"manifest.json", "split_report.json", "LICENSE.txt", "environment.json",
             "results/validation.json", "results/candidate_heads.json",
             "features/signature.json", "features/face_feature_names.json"}
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Duplicate archive members")
    for item in archive.infolist():
        name = item.filename
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or "\\" in name
                or ":" in name or (item.external_attr >> 16) & 0o170000 == 0o120000):
            raise ValueError(f"Unsafe archive path: {name}")
        feature = len(path.parts) == 2 and path.parts[0] == "features" and path.suffix == ".npz"
        if name not in fixed and not feature:
            raise ValueError(f"Unexpected archive member: {name}")
        if item.file_size > 25_000_000:
            raise ValueError(f"Unexpectedly large member: {name}")
    if not fixed.issubset(names) or sum(i.file_size for i in archive.infolist()) > 150_000_000:
        raise ValueError("Incomplete or unexpectedly large export")
    return set(names)


def verify_head(head, width):
    if (head["format"] != "standard_scaler_multinomial_logistic_v1"
            or head["classes"] != LABELS):
        raise ValueError("Unsupported classifier format or class order")
    shapes = {"mean": (width,), "scale": (width,),
              "coefficients": (6, width), "intercept": (6,)}
    for key, shape in shapes.items():
        value = np.asarray(head[key], dtype=float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid classifier {key}")
    if np.any(np.asarray(head["scale"]) <= 0):
        raise ValueError("Classifier scale must be positive")


def paired_actor_intervals(predictions, baseline, candidate, repeats=5000):
    """Resample whole actors, preserving the pairing between two classifiers.

    These describe validation sampling uncertainty, not an independent test or
    a correction for having selected classifiers on these validation actors.
    """
    modality = candidate.split("_")[0]
    actors = sorted({row["actor"] for row in predictions})
    names = LABELS + ["surprised", "abstain"]
    matrices = np.zeros((len(actors), 2, 8, 8), dtype=int)
    for row in predictions:
        gold = row["gold"][modality]
        if len(gold) != 1:
            continue
        actor = actors.index(row["actor"])
        for j, model in enumerate([baseline, candidate]):
            matrices[actor, j, names.index(gold[0]), names.index(row["predicted"][model])] += 1

    def summarize(matrix):
        true_positive = np.diagonal(matrix, axis1=-2, axis2=-1)[..., :6]
        denominator = matrix.sum(-1)[..., :6] + matrix.sum(-2)[..., :6]
        f1 = np.divide(2 * true_positive, denominator,
                       out=np.zeros_like(denominator, dtype=float), where=denominator > 0).mean(-1)
        accuracy = true_positive.sum(-1) / matrix.sum(axis=(-2, -1))
        return accuracy, f1

    generator = np.random.default_rng(20261004)
    draws = generator.integers(0, len(actors), size=(repeats, len(actors)))
    accuracy, f1 = summarize(matrices[draws].sum(1))
    result = {"actors": len(actors), "replicates": repeats, "seed": 20261004}
    for name, samples in [("accuracy", accuracy), ("macro_f1", f1)]:
        delta = samples[:, 1] - samples[:, 0]
        result[name + "_delta_interval95"] = np.quantile(delta, [0.025, 0.975]).tolist()
    return result


def audit(archive_path, root, trusted_manifest, output):
    archive_path, root = Path(archive_path), Path(root)
    if root.exists():
        raise ValueError("Use a new destination; the original experiment must remain intact")
    with zipfile.ZipFile(archive_path) as archive:
        names = checked_members(archive)
        read = lambda name: json.loads(archive.read(name))
        manifest = read("manifest.json")
        # Compare parsed contents: Windows and Linux JSON newlines differ.
        if manifest != json.loads(Path(trusted_manifest).read_text(encoding="utf-8")):
            raise ValueError("Colab manifest differs from verified official local metadata")
        manifest_sha = hashlib.sha256(archive.read("manifest.json")).hexdigest()
        report, checkpoints = read("results/validation.json"), read("results/candidate_heads.json")
        signature = read("features/signature.json")
        for item in [report, checkpoints, signature]:
            if item["manifest_sha256"] != manifest_sha:
                raise ValueError("Manifest checksum mismatch")
        if report["feature_signature"] != signature or checkpoints["feature_signature"] != signature:
            raise ValueError("Feature signatures disagree")
        if report["test_evaluated"] or report["production_models_changed"]:
            raise ValueError("Unexpected experiment stage")
        source_paths = {"extractor_sha256": "training/features.py",
                        "face_rules_sha256": "src/faceexpression/mediapipe_analyzer.py",
                        "fusion_rules_sha256": "src/streaming/emotion_state_manager.py",
                        "voice_builder_sha256": "src/streaming/unified_pipeline.py"}
        source_matches = {key: digest(path) == signature[key] for key, path in source_paths.items()}
        source_matches["fit_code_sha256"] = digest("training/fit.py") == report["fit_code_sha256"]
        if not all(source_matches.values()):
            raise ValueError("Experiment source differs; review before auditing this export")
        rows = manifest["rows"]
        mapping = actor_splits(row["actor"] for row in rows)
        if any(row["split"] != mapping[row["actor"]] for row in rows):
            raise ValueError("Actor split leakage or changed partition")
        development = [row for row in rows if row["split"] != "test"]
        expected = {f'features/{row["id"]}.npz' for row in development}
        if expected != {name for name in names if name.endswith(".npz")}:
            raise ValueError("Missing, extra or final-test features")
        heads = checkpoints["heads"]
        for modality, width in [("voice", 768), ("face", 104), ("fusion", 14)]:
            verify_head(heads[modality], width)
        if (checkpoints["labels"] != LABELS
                or checkpoints["face_feature_names"] != read("features/face_feature_names.json")
                or len(set(checkpoints["face_feature_names"])) != 52):
            raise ValueError("Feature/class order mismatch")
        records = []
        for row in development:
            with np.load(io.BytesIO(archive.read(f'features/{row["id"]}.npz')), allow_pickle=False) as cached:
                voice, face = cached["voice"], cached["face"]
                metadata = json.loads(str(cached["metadata"]))
            if voice.shape != (768,) or face.shape != (104,) or metadata["id"] != row["id"]:
                raise ValueError("Feature shape or sample ID mismatch")
            if not np.isfinite(voice).all() or not np.isfinite(face).all():
                raise ValueError("Nonfinite model features")
            if row["split"] != "validation":
                continue
            present = metadata["face_state"] is not None
            voice_scores = predict_exported(heads["voice"], voice)
            face_scores = predict_exported(heads["face"], face) if present else np.zeros(6)
            coverage = metadata["face_state"]["reliability"] if present else 0
            fusion_scores = predict_exported(heads["fusion"], np.r_[voice_scores, face_scores, coverage, float(present)])
            predicted = {
                "voice_baseline": metadata["voice_state"]["emotion"].lower(),
                "face_baseline": metadata["face_state"]["emotion"].lower() if present else "abstain",
                "fusion_baseline": metadata["fusion_prediction"],
                "voice_candidate": LABELS[int(voice_scores.argmax())],
                "face_candidate": LABELS[int(face_scores.argmax())] if present else "abstain",
                "fusion_candidate": LABELS[int(fusion_scores.argmax())],
                "fusion_equal_average": LABELS[int((voice_scores + face_scores).argmax())],
            }
            predicted["fusion_voice_only"] = predicted["voice_candidate"]
            predicted["fusion_face_only"] = predicted["face_candidate"]
            records.append({"id": row["id"], "actor": row["actor"],
                            "gold": {m: row[m + "_gold"] for m in ["voice", "face", "fusion"]},
                            "predicted": predicted})
        if records != report["predictions"]:
            raise ValueError("Exported classifiers do not reproduce saved predictions")
        for name, expected_metrics in report["validation"].items():
            modality = name.split("_")[0]
            actual = metrics([r["gold"][modality] for r in records],
                             [r["predicted"][name] for r in records])
            if actual != expected_metrics:
                raise ValueError(f"Metrics do not reproduce: {name}")
        comparisons = {}
        for baseline, candidate in [(m + "_baseline", m + "_candidate") for m in ["voice", "face", "fusion"]] + [
                ("fusion_equal_average", "fusion_candidate"),
                ("fusion_voice_only", "fusion_candidate"), ("fusion_face_only", "fusion_candidate")]:
            comparisons[candidate + "_vs_" + baseline] = paired_actor_intervals(records, baseline, candidate)
        supports = {m: dict(Counter(r["gold"][m][0] for r in records if len(r["gold"][m]) == 1))
                    for m in ["voice", "face", "fusion"]}
        summary = {"archive_sha256": digest(archive_path), "manifest_sha256": manifest_sha,
                   "verified_feature_records": len(development), "verified_predictions": len(records),
                   "verified_exported_heads": list(heads), "source_matches": source_matches,
                   "split_actor_counts": dict(Counter(mapping.values())),
                   "reference_support": supports, "paired_actor_bootstrap": comparisons,
                   "sampling_caveat": "Descriptive validation intervals; selection optimism is not corrected",
                   "test_evaluated": False, "production_models_changed": False}
        # Extraction happens only after all checks, into a previously absent directory.
        root.mkdir(parents=True)
        for name in sorted(names):
            destination = root.joinpath(*PurePosixPath(name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
    shutil.copyfile(archive_path, root / "original_colab_export.zip")
    save_json(root / "results/audit.json", summary)
    output = Path(output)
    experiment = "crema_full" if manifest["per_actor"] == 0 else "crema_pilot"
    save_json(output / f"{experiment}_validation.json", report)
    save_json(output / f"{experiment}_audit.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/colab_crema_pilot"))
    parser.add_argument("--trusted-manifest", type=Path, default=Path("data/crema_pilot/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/evaluation"))
    options = parser.parse_args()
    audit(options.archive, options.root, options.trusted_manifest, options.output)
