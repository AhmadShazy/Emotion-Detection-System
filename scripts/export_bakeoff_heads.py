"""
scripts/export_bakeoff_heads.py
===============================
Turns the two winning bake-off settings into weights the app can load.

The bake-off (docs/MODEL_BAKEOFF.md) only scored its heads; it did not save
them. This script refits them from the cached features, on the TRAIN actors,
with the C and sad offset already recorded in docs/evaluation/*_bakeoff.json
(nothing is re-selected), and checks that validation accuracy matches the
report before writing anything.

  voice   SpeechBrain (768) + emotion2vec+ base (768) embeddings
  face    EmotiEffLib B0 mean+std (2560) + blendshape mean+std (104)
  fusion  a voice+face head on the two new heads' scores. The bake-off did not
          have one, and the served fusion head was fitted on the OLD heads'
          scores, so it cannot be reused. Same recipe as before: fitted on the
          fusion_train actors, C and sad offset by actor-grouped CV there.

The locked test actors are never opened. EXPERIMENTAL: neither head passed
protocol v2 on the fusion_train check, and emotion2vec+ has probably seen
CREMA-D, so the voice numbers may be too good.

  python scripts/export_bakeoff_heads.py --root DATA
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.crema import LABELS, build_rows, save_json  # noqa: E402
from training.fit import export_head, predict_exported  # noqa: E402
from scripts.voice_bakeoff import select_head  # noqa: E402

OUTPUT = Path("src/core/models/bakeoff_heads_v1.json")
TOLERANCE = 0.005   # allowed difference from the reported validation accuracy


def build(c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=c, class_weight="balanced", max_iter=5000, random_state=20261002))


def fit(c, x, y):
    from sklearn.exceptions import ConvergenceWarning
    model = build(c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x, y)
    if list(model.classes_) != LABELS:
        raise ValueError("Unexpected class order")
    return export_head(model)


def recorded(path, name):
    entry = json.loads(Path(path).read_text())["results"][name]
    selection = entry.get("selection") or entry["head_selection"]
    reported = (entry.get("head") or entry)["validation"]["accuracy_unique"]
    return selection["selected_C"], selection["selected_sad_offset"], reported


def main():
    from src.core import crema_heads
    from training.final_candidate import labels_of, shift_sad
    from training.regression_followup import summarize

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    features = args.root / "features"

    rows = [r for r in build_rows((args.root / "summaryTable.csv").read_text(encoding="utf-8"))
            if r["split"] != "test"]
    voice, face, served = [], [], []
    for row in rows:
        name = f"{row['id']}.npz"
        sb = np.load(features / "speechbrain" / name)["embedding"]
        voice.append(np.concatenate([sb, np.load(features / "e2v_base" / name)["embedding"]]))
        d = np.load(features / "face" / name)
        blend = d["blend"]
        if len(blend) and d["eff"].size:
            stats = np.concatenate([blend.mean(0), blend.std(0)])
            face.append(np.concatenate([d["eff"], stats]))
            reading = crema_heads.predict_av(crema_heads._predict("voice", sb),
                                             crema_heads._predict("face", stats), 1.0)
            served.append(reading["emotion"])
        else:
            face.append(None)
            served.append("abstain")
    voice = np.stack(voice).astype(np.float64)
    split = np.array([r["split"] for r in rows])
    actors = np.array([r["actor"] for r in rows])
    ok = np.array([f is not None for f in face])

    heads, offsets, report = {}, {}, {}

    def check(name, probabilities, offset, index, reported):
        """probabilities: one row per clip in index; None rows were removed already."""
        gold = [rows[i][name + "_gold"] for i in index]
        result = summarize(gold, labels_of(shift_sad(probabilities, offset)))
        report[name] = {"validation_accuracy": result["accuracy_unique"],
                        "validation_macro_f1": result["macro_f1_unique"],
                        "validation_sad_recall": result["recall_unique"]["sad"],
                        "bakeoff_reported_accuracy": reported}
        print(name, json.dumps(report[name]), flush=True)
        if reported is not None and abs(result["accuracy_unique"] - reported) > TOLERANCE:
            raise SystemExit(f"{name}: refit does not reproduce the bake-off; nothing written")

    single = {n: np.array([len(r[n + "_gold"]) == 1 for r in rows]) for n in ("voice", "face", "fusion")}
    raw = {}
    for name, path, entry in (
            ("voice", "docs/evaluation/voice_bakeoff.json", "speechbrain+e2v_base"),
            ("face", "docs/evaluation/face_bakeoff.json", "eff_plus_blend")):
        c, offsets[name], reported = recorded(path, entry)
        usable = np.ones(len(rows), bool) if name == "voice" else ok
        matrix = voice if name == "voice" else np.stack(
            [f if f is not None else np.zeros(2664) for f in face]).astype(np.float64)
        index = np.flatnonzero((split == "train") & usable & single[name])
        heads[name] = fit(c, matrix[index], np.array([rows[i][name + "_gold"][0] for i in index]))
        raw[name] = predict_exported(heads[name], matrix)
        held = np.flatnonzero((split == "validation") & usable)
        check(name, raw[name][held], offsets[name], held, reported)

    # Voice+face head on the new scores; coverage and face-found are constants
    # (1.0), as in serving, so they carry no weight.
    x = np.column_stack([raw["voice"], raw["face"], np.ones((len(rows), 2))])
    index = np.flatnonzero((split == "fusion_train") & ok & single["fusion"])
    y = np.array([rows[i]["fusion_gold"][0] for i in index])
    _, record = select_head(x[index], y, actors[index], [served[i] for i in index])
    heads["fusion"] = fit(record["selected_C"], x[index], y)
    offsets["fusion"] = record["selected_sad_offset"]
    held = np.flatnonzero((split == "validation") & ok)
    check("fusion", predict_exported(heads["fusion"], x[held]), offsets["fusion"], held, None)
    old = summarize([rows[i]["fusion_gold"] for i in held], [served[i] for i in held])
    report["fusion"]["served_fusion_accuracy_same_clips"] = old["accuracy_unique"]
    report["fusion"]["served_fusion_sad_recall_same_clips"] = old["recall_unique"]["sad"]
    report["fusion"]["selection_policy"] = record["selection_policy"]
    print("fusion", json.dumps(report["fusion"]))

    save_json(args.output, {
        "format": "bakeoff_heads_v1", "status": "experimental_not_promoted", "labels": LABELS,
        "sad_offsets": offsets, "heads": heads,
        "face_feature_names": crema_heads._load()["face_feature_names"],
        "voice_feature_format": "SpeechBrain 768 then emotion2vec_plus_base utterance 768",
        "face_feature_format": "EmotiEffLib enet_b0_8_best_vgaf mean 1280, std 1280, then blendshape mean 52, std 52",
        "validation": report})
    print("wrote", args.output)


if __name__ == "__main__":
    main()
