"""Evaluate the installed text model and seven-class pipeline on GoEmotions.

Two tasks are scored on the same RoBERTa outputs:
  * the seven-class family decision (the locked accuracy number), and
  * the payload label the LLM receives (guilt, anxiety, frustration, ...),
    for the shared mapping table AND for the legacy keyword refinement that
    v1.6 removed, so the two can be compared on identical predictions.

Download test.tsv, emotions.txt and ekman_mapping.json from the official
google-research/google-research/goemotions/data directory into a local folder.
No training, threshold search, API calls, or LLM forwarding happens here.
"""

import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CORE_LABELS = ("happy", "angry", "sad", "fear", "surprised", "disgust", "neutral")


def load_examples(directory, limit=0, seed=42):
    """Keep multilabel gold answers; do not turn their first label into truth."""
    names = (directory / "emotions.txt").read_text(encoding="utf-8").splitlines()
    groups = json.loads((directory / "ekman_mapping.json").read_text(encoding="utf-8"))
    aliases = {"joy": "happy", "anger": "angry", "sadness": "sad", "surprise": "surprised"}
    gold_mapping = {name: aliases.get(group, group)
                    for group, labels in groups.items() for name in labels}
    gold_mapping["neutral"] = "neutral"
    with (directory / "test.tsv").open(encoding="utf-8", newline="") as handle:
        rows = [{"id": row[2], "text": row[0],
                 "gold": sorted({gold_mapping[names[int(i)]] for i in row[1].split(",")}),
                 "gold_source": sorted({names[int(i)] for i in row[1].split(",")})}
                for row in csv.reader(handle, delimiter="\t")]
    if limit:
        rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    return rows


def classification_metrics(gold, predicted):
    """Single-core-label macro F1 plus per-class recall, including rare classes."""
    per_class = {}
    matrix = {label: {other: 0 for other in CORE_LABELS} for label in CORE_LABELS}
    for expected, actual in zip(gold, predicted):
        matrix[expected][actual] += 1
    for label in CORE_LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted_count = sum(row[label] for row in matrix.values())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * tp / (support + predicted_count) if support + predicted_count else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return {
        "examples": len(gold),
        "accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold) if gold else 0.0,
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(CORE_LABELS),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def legacy_keyword_label(base, text):
    """Frozen copy of LLMAdapter.map_emotion as it was before contract v1.6.

    Kept only so the evaluation can measure the old keyword refinement and the
    new mapping table on the same predictions. Not used by the API.
    """
    import re

    def has(terms):
        stems = {"annoy", "frustrat", "irritat", "stress", "regret", "panic"}
        return any(re.search(r"\b" + re.escape(t) + (r"\w*" if t in stems else "") + r"\b", text)
                   for t in terms)

    text = text.lower()
    if base == "sad":
        if has(["overwhelmed", "stress", "anxious", "worried"]): return "anxiety"
        if has(["sorry", "regret", "my fault"]): return "guilt"
        if has(["ashamed", "embarrassed", "humiliated"]): return "shame"
    elif base == "angry":
        if has(["annoy", "ugh", "frustrat", "irritat"]): return "frustration"
        if has(["gross", "ew", "disgusting"]): return "disgust"
    elif base == "happy":
        if has(["great", "amazing", "love", "wonderful", "fantastic"]): return "joy"
    elif base == "neutral":
        if has(["fine", "okay", "alright", "chill"]): return "calm"
        if has(["hope", "wish", "care", "worried about"]): return "concerned"
    elif base == "fear":
        if has(["worry", "nervous", "anxious", "panic"]): return "anxiety"
    return base


def payload_label_metrics(rows, table_labels, legacy_labels):
    """Payload-label agreement with human GoEmotions labels (mapped by the table).

    A prediction counts as correct when it equals the payload label of any of
    the row's gold go_emotions labels. Per-label recall is reported for the
    labels that the old pipeline could only reach through keywords.
    """
    from src.core.emotion_labels import to_payload_label

    gold_sets = [{to_payload_label(g) for g in row["gold_source"]} for row in rows]
    refined = ("joy", "guilt", "shame", "anxiety", "frustration")

    def summary(predicted):
        recall = {}
        for label in refined:
            hits = [p == label for gold, p in zip(gold_sets, predicted) if label in gold]
            recall[label] = {"support": len(hits),
                             "recall": (sum(hits) / len(hits)) if hits else None}
        return {
            "accuracy": sum(p in gold for gold, p in zip(gold_sets, predicted)) / len(rows),
            "refined_label_recall": recall,
        }

    return {"mapping_table": summary(table_labels),
            "legacy_keywords": summary(legacy_labels)}


def score_rows(rows, scores):
    from src.streaming.emotion_state_manager import EmotionStateManager
    from src.streaming.unified_pipeline import build_text_state

    predictions = []      # seven-class family (the locked accuracy number)
    table_labels = []     # payload label from the shared mapping table
    legacy_labels = []    # payload label from the pre-v1.6 keyword rules
    with contextlib.redirect_stdout(io.StringIO()):
        for row, prediction in zip(rows, scores):
            selected = sorted((p for p in prediction if p["score"] > 0.05),
                              key=lambda p: p["score"], reverse=True)
            state = build_text_state(row["text"], selected)
            result = EmotionStateManager().fuse(state, None, None)
            family = result["dominant_family"]
            predictions.append(family)
            table_labels.append(result["dominant_emotion"])
            legacy_labels.append(legacy_keyword_label(family, row["text"])
                                 if result["confidence"] > 0 else family)
    single = [(row["gold"][0], pred) for row, pred in zip(rows, predictions) if len(row["gold"]) == 1]
    return {
        "all_examples": len(rows),
        "top1_in_gold_set_accuracy": sum(pred in row["gold"] for row, pred in zip(rows, predictions)) / len(rows),
        "single_core_label": classification_metrics([r[0] for r in single], [r[1] for r in single]),
        "payload_label": payload_label_metrics(rows, table_labels, legacy_labels),
    }, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prediction-cache", type=Path, required=True)
    parser.add_argument("--reuse-predictions", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates the complete official test split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size < 1 or args.threads < 1:
        parser.error("limit must be nonnegative; batch-size and threads must be positive")

    rows = load_examples(args.data_dir, args.limit, args.seed)
    if not rows:
        parser.error("test dataset is empty")
    fingerprint = {name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
                   for name in ("test.tsv", "emotions.txt", "ekman_mapping.json")}
    ids = [row["id"] for row in rows]
    start = time.perf_counter()
    if args.reuse_predictions:
        cache = json.loads(args.prediction_cache.read_text(encoding="utf-8"))
        if cache["dataset_sha256"] != fingerprint or cache["ids"] != ids:
            parser.error("prediction cache does not match this dataset/sample")
        predictions = cache["predictions"]
        model = cache["model"]
    else:
        import torch
        from src.core.console import enable_utf8_console
        from src.core.model_registry import registry

        enable_utf8_console()
        torch.set_num_threads(args.threads)
        registry._load_roberta()
        pipe = registry.get("roberta")
        model = {"id": pipe.model.config._name_or_path,
                 "revision": getattr(pipe.model.config, "_commit_hash", None)}
        predictions = []
        for index in range(0, len(rows), args.batch_size):
            batch = [row["text"] for row in rows[index:index + args.batch_size]]
            predictions.extend(pipe(batch, batch_size=args.batch_size, truncation=True))
            if index % (args.batch_size * 20) == 0:
                print(f"Evaluated {len(predictions)}/{len(rows)}", flush=True)
        args.prediction_cache.parent.mkdir(parents=True, exist_ok=True)
        args.prediction_cache.write_text(json.dumps({"dataset_sha256": fingerprint, "ids": ids,
                                                     "model": model, "predictions": predictions}), encoding="utf-8")
    if len(predictions) != len(rows):
        parser.error("prediction count does not match dataset")
    metrics, actual = score_rows(rows, predictions)
    report = {
        "dataset": "Official GoEmotions test.tsv",
        "source": "https://github.com/google-research/google-research/tree/master/goemotions/data",
        "dataset_sha256": fingerprint, "model": model, "limit": args.limit, "seed": args.seed,
        "task": "Top-1 seven-core emotion before adapter; gold labels use Google's Ekman mapping",
        "limitations": "Not 28-label exact-match accuracy, voice/face accuracy, or deployment-domain accuracy. No test-set tuning.",
        "metrics": metrics,
        "examples": [{"id": row["id"], "gold": row["gold"], "predicted": pred}
                     for row, pred in zip(rows, actual)],
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        if (baseline["dataset_sha256"] != fingerprint or baseline["model"] != model
                or [r["id"] for r in baseline["examples"]] != ids):
            parser.error("baseline uses different examples or model weights")
        report["comparison"] = {
            "top1_accuracy_delta": metrics["top1_in_gold_set_accuracy"] - baseline["metrics"]["top1_in_gold_set_accuracy"],
            "single_core_macro_f1_delta": metrics["single_core_label"]["macro_f1"] - baseline["metrics"]["single_core_label"]["macro_f1"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics": metrics, "comparison": report.get("comparison")}, indent=2))


if __name__ == "__main__":
    main()
