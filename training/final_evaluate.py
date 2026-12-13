"""Score the frozen candidate on the locked test actors exactly once."""
import json
from pathlib import Path

import numpy as np

from training.crema import LABELS, digest, save_json
from training.final_candidate import OUTPUT, baselines, candidate_predictions, load_features, screen_v2
from training.recovery import require_complete
from training.regression_followup import summarize

RESULT = Path("docs/evaluation/crema_final_test.json")
LOCK = OUTPUT / "test_scored.lock"
# Everything except these must match the development feature extraction.
# The three rule hashes changed after the Colab extraction (commit 0db0e17).
# They shape only the stored baseline labels, which on the test set therefore
# reflect today's serving rules. Re-extracting 30 validation clips showed
# identical voice embeddings, the same face found/coverage, max face-feature
# difference 0.02 (GPU vs CPU) and 1/30 face, 2/30 fusion candidate flips:
# docs/evaluation/crema_feature_equivalence.json.
ALLOWED_SIGNATURE_DIFFERENCES = {"manifest_sha256", "device", "face_rules_sha256",
                                 "fusion_rules_sha256", "voice_builder_sha256"}


def check_signature(frozen, test_signature):
    development = frozen["feature_signature"]
    differences = sorted(key for key in set(development) | set(test_signature)
                         if development.get(key) != test_signature.get(key))
    unexpected = [key for key in differences if key not in ALLOWED_SIGNATURE_DIFFERENCES]
    if unexpected:
        raise ValueError(f"Test features were made by a different extractor/model: {unexpected}")
    return differences


def actor_bootstrap(rows, gold_key, first, second, draws=5000, seed=20261213):
    """Paired difference (second - first) in macro F1 and sad recall, resampling actors."""
    actors = sorted({row["actor"] for row in rows})
    by_actor = {actor: [i for i, row in enumerate(rows) if row["actor"] == actor] for actor in actors}
    rng = np.random.default_rng(seed)
    differences = {"macro_f1": [], "accuracy": [], "sad_recall": []}
    for _ in range(draws):
        index = [i for actor in rng.choice(actors, len(actors)) for i in by_actor[actor]]
        gold = [rows[i][gold_key] for i in index]
        a = summarize(gold, [first[i] for i in index])
        b = summarize(gold, [second[i] for i in index])
        differences["macro_f1"].append(b["macro_f1_unique"] - a["macro_f1_unique"])
        differences["accuracy"].append(b["accuracy_unique"] - a["accuracy_unique"])
        differences["sad_recall"].append(b["recall_unique"]["sad"] - a["recall_unique"]["sad"])
    return {name: {"mean": float(np.mean(values)), "ci95": [float(np.percentile(values, 2.5)),
                   float(np.percentile(values, 97.5))]} for name, values in differences.items()}


def evaluate(root, output=OUTPUT, result_path=RESULT, draws=5000):
    root, output, result_path = Path(root), Path(output), Path(result_path)
    lock = output / LOCK.name
    if lock.exists() or result_path.exists():
        raise RuntimeError("The locked test has already been scored once; refusing to score again")
    frozen_path = output / "frozen.json"
    if not frozen_path.exists():
        raise RuntimeError("No frozen candidate; run training.final_candidate first")
    expected = json.loads((output / "frozen.sha256.json").read_text())["frozen_sha256"]
    if digest(frozen_path) != expected:
        raise RuntimeError("frozen.json changed after freezing")
    frozen = json.loads(frozen_path.read_text())
    require_complete(root)
    differences = check_signature(frozen, json.loads((root / "features/signature.json").read_text()))
    # Write the lock first: a crash after this point still counts as the one look.
    save_json(lock, {"frozen_sha256": expected, "note": "Locked test opened for scoring"})
    rows, x, metadata = load_features(root, lambda split: split == "final_test")
    predicted = candidate_predictions(frozen, x, metadata)
    predicted.update({m + "_baseline": labels for m, labels in baselines(metadata).items()})
    results = {name: summarize([row[name.split("_")[0] + "_gold"] for row in rows], labels)
               for name, labels in predicted.items()}
    report = {"stage": "final_locked_test", "clips": len(rows),
              "actors": sorted({row["actor"] for row in rows}),
              "frozen_sha256": expected, "signature_differences_allowed": differences,
              "protocol": frozen["protocol"], "selection": frozen["selection"], "results": results,
              "screen_v2": {}, "actor_bootstrap_candidate_minus_baseline": {}}
    for modality in ["voice", "face", "fusion"]:
        report["screen_v2"][modality] = screen_v2(results[modality + "_candidate"],
                                                  results[modality + "_baseline"])
        report["actor_bootstrap_candidate_minus_baseline"][modality] = actor_bootstrap(
            rows, modality + "_gold", predicted[modality + "_baseline"],
            predicted[modality + "_candidate"], draws=draws)
    report["predictions"] = [{"id": row["id"], "actor": row["actor"],
        "gold": {m: row[m + "_gold"] for m in ["voice", "face", "fusion"]},
        "predicted": {name: labels[i] for name, labels in predicted.items()}}
        for i, row in enumerate(rows)]
    save_json(result_path, report)
    print(json.dumps({name: {"accuracy": r["accuracy_unique"], "macro_f1": r["macro_f1_unique"],
                             "sad_recall": r["recall_unique"]["sad"]} for name, r in results.items()}, indent=2))
    print(json.dumps({m: s["passes"] for m, s in report["screen_v2"].items()}))
    return report
