"""
scripts/measure_voice_classes.py
================================
Flaw #7 (FYP 2 Phase 3): the voice-only reading has 4 classes and the
sarcasm pattern (positive words, angry voice) is never flagged. Read-only: it
changes no setting and writes one JSON report.

Part 1 - voice classes
----------------------
SpeechBrain's IEMOCAP model knows happy, angry, neutral and sad. The CREMA-D
voice head (src/core/crema_heads.py) reads the SAME wav2vec2 embedding and
knows six (adds disgust and fear), but it failed the sadness rule on the
locked test, so it is served only inside the voice+face head.

This script scores, on held-out actors, ways of giving the voice-only path
six classes:

  current      SpeechBrain alone (what is served today)
  head         the voice head alone
  blend w      w * SpeechBrain + (1 - w) * head, w in 0.1 .. 0.9
  graft k      SpeechBrain keeps its four-way split; the head's fear and
               disgust mass (times k, capped at 0.9) is added on top and
               SpeechBrain's four scores share what is left

Selection: chosen on the 15 validation actors under the same acceptance rule
as the locked test (protocol v2 in training/final_candidate.py: accuracy at
most 1 point lower, macro F1 not lower, sad F1 not lower, sad recall at most
5 points lower, other F1 at most 0.05 lower, precision guard), best macro F1
among those that pass. Checked on the 12 fusion_train actors, which the voice
head never trained on. The 15 locked test actors are never loaded.

Part 2 - sarcasm pattern
------------------------
The new conflict rule fires when the words read positive (the text family is
happy) and the voice reads angry. No sarcasm-labelled audio is available, so
this measures HOW OFTEN it fires on CREMA-D validation (scripted, mostly
neutral sentences) and which voice label the humans actually heard when it
does: a false-alarm check, not an accuracy score.

Usage (needs the CREMA-D feature cache, so run it on the laptop):

    python -m scripts.measure_voice_classes --root data/colab_crema_full
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT = Path("docs/evaluation/voice_classes.json")
SPLITS = ("validation", "fusion_train")
BLEND_WEIGHTS = [round(0.1 * i, 1) for i in range(1, 10)]
GRAFT_FACTORS = [0.5, 1.0, 1.5, 2.0]
# The RoBERTa results for the 12 CREMA-D sentences, saved by tune_fusion.py.
ROBERTA_SOURCE = Path("docs/evaluation/fusion_tuning.json")


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def speechbrain_matrix(metadata, labels):
    """SpeechBrain's four scores per clip, in the six-label order (0 for fear/disgust)."""
    from src.core.emotion_labels import to_payload_label
    matrix = np.zeros((len(metadata), len(labels)))
    for i, meta in enumerate(metadata):
        for code, score in meta["voice_scores"].items():
            matrix[i, labels.index(to_payload_label(code))] += float(score)
    return matrix


def head_matrix(x_voice):
    """The voice head's served (sad-offset) scores per clip."""
    from src.core import crema_heads
    heads = crema_heads._load()
    offset = heads["sad_offsets"]["voice"]
    return np.stack([crema_heads._shift_sad(crema_heads._predict("voice", row), offset)
                     for row in x_voice])


def candidates(sb, head, labels):
    """Every candidate's 6-class score matrix, by name."""
    from src.core.voice_classes import graft
    out = {"current": sb, "head": head}
    for w in BLEND_WEIGHTS:
        out[f"blend_{w}"] = w * sb + (1.0 - w) * head
    for k in GRAFT_FACTORS:
        out[f"graft_{k}"] = np.stack([
            [g.get(label, 0.0) for label in labels]
            for g in (graft(dict(zip(labels, s)), dict(zip(labels, h)), k)
                      for s, h in zip(sb, head))])
    return out


def label_list(matrix, labels):
    return [labels[i] for i in matrix.argmax(axis=1)]


def brief(score, labels):
    return {"accuracy": score["accuracy_unique"], "macro_f1": score["macro_f1_unique"],
            "recall": score["recall_unique"],
            "f1": {label: score["per_class"][label]["f1"] for label in labels}}


def sarcasm_check(rows, voice_labels, voice_conf, roberta):
    """How often text-happy + voice-angry fires, and what humans heard then."""
    from src.streaming.emotion_state_manager import EmotionStateManager
    from src.streaming.unified_pipeline import build_text_state
    manager = EmotionStateManager()
    fired, by_sentence, heard = 0, {}, {}
    for row, label, conf in zip(rows, voice_labels, voice_conf):
        text = build_text_state(row["reference_text"], roberta[row["reference_text"]])
        voice = {"emotion": label, "confidence": float(conf), "reliability": 1.0}
        with _quiet():
            flag, kind, _ = manager.detect_conflict(text, voice, None)
        if flag and kind == "possible_sarcasm":
            fired += 1
            by_sentence[row["reference_text"]] = by_sentence.get(row["reference_text"], 0) + 1
            gold = row["voice_gold"][0] if len(row["voice_gold"]) == 1 else "no_majority"
            heard[gold] = heard.get(gold, 0) + 1
    return {"clips": len(rows), "fired": fired, "rate": fired / max(1, len(rows)),
            "fired_by_sentence": by_sentence, "human_voice_label_when_fired": heard}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/colab_crema_full"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()

    from training.crema import LABELS
    from training.final_candidate import load_features, screen_v2
    from training.final_evaluate import actor_bootstrap
    from training.regression_followup import summarize

    labels = list(LABELS)
    data = {}
    for split in SPLITS:
        # One split at a time, by exact name: the locked test rows are never read.
        rows, x, metadata = load_features(options.root, lambda s, wanted=split: s == wanted)
        if not rows:
            raise SystemExit(f"No {split} rows under {options.root}")
        sb, head = speechbrain_matrix(metadata, labels), head_matrix(x["voice"])
        data[split] = {"rows": rows, "gold": [row["voice_gold"] for row in rows],
                       "matrices": candidates(sb, head, labels)}
        print(f"{split}: {len(rows)} clips, {len({r['actor'] for r in rows})} actors", flush=True)

    results = {}
    for split, d in data.items():
        results[split] = {}
        base = summarize(d["gold"], label_list(d["matrices"]["current"], labels))
        for name, matrix in d["matrices"].items():
            score = summarize(d["gold"], label_list(matrix, labels))
            results[split][name] = {"metrics": brief(score, labels),
                                    "screen_v2": screen_v2(score, base)}

    passing = [n for n, r in results["validation"].items()
               if n != "current" and r["screen_v2"]["passes"]]
    chosen = max(passing, key=lambda n: results["validation"][n]["metrics"]["macro_f1"]) \
        if passing else None

    report = {
        "purpose": "Six voice classes for the voice-only path (flaw #7)",
        "root": str(options.root), "splits_used": list(SPLITS), "test_split_loaded": False,
        "selection_rule": "protocol v2 vs current on validation; best macro F1 among passing; "
                          "confirmed on fusion_train (v2 again + actor bootstrap)",
        "passing_on_validation": passing, "chosen": chosen, "results": results,
    }
    if chosen:
        for split, d in data.items():
            first = label_list(d["matrices"]["current"], labels)
            second = label_list(d["matrices"][chosen], labels)
            report.setdefault("bootstrap_chosen_minus_current", {})[split] = actor_bootstrap(
                d["rows"], "voice_gold", first, second, draws=2000)
        report["confirmed_on_fusion_train"] = results["fusion_train"][chosen]["screen_v2"]["passes"]

    # Part 2: the sarcasm pattern, with the voice reading the chosen setting serves.
    roberta = json.loads(ROBERTA_SOURCE.read_text())["roberta_results"]
    voice_name = chosen or "current"
    report["sarcasm_pattern"] = {}
    for split, d in data.items():
        matrix = d["matrices"][voice_name]
        report["sarcasm_pattern"][split] = sarcasm_check(
            d["rows"], label_list(matrix, labels), matrix.max(axis=1), roberta)
    report["sarcasm_pattern"]["voice_reading"] = voice_name

    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2))
    for split in SPLITS:
        print(f"\n[{split}]")
        for name in ["current", "head"] + ([chosen] if chosen else []):
            m = results[split][name]["metrics"]
            print(f"  {name:12s} acc {m['accuracy']:.4f}  F1 {m['macro_f1']:.4f}  "
                  f"recall " + " ".join(f"{k[:3]} {v:.2f}" for k, v in m["recall"].items())
                  + f"  v2 {results[split][name]['screen_v2']['passes']}")
    print("\nAll candidates on validation:")
    for name, r in results["validation"].items():
        m = r["metrics"]
        print(f"  {name:12s} acc {m['accuracy']:.4f}  F1 {m['macro_f1']:.4f}  "
              f"sad recall {m['recall']['sad']:.2f}  v2 {r['screen_v2']['passes']}  "
              f"worst shortfall {r['screen_v2']['worst_shortfall']:.3f}")
    print(f"\nPassing on validation: {passing}")
    print(f"Chosen: {chosen}; confirmed on fusion_train: {report.get('confirmed_on_fusion_train')}")
    print(f"Bootstrap: {report.get('bootstrap_chosen_minus_current')}")
    print(f"Sarcasm pattern: {report['sarcasm_pattern']}")
    print(f"Report: {options.output}")


if __name__ == "__main__":
    main()
