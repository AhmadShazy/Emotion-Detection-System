"""
scripts/face_bakeoff.py
=======================
Face model bake-off on CREMA-D (FYP 2, model research of 19 Dec 2026).

Question: does a face-image CNN trained on AffectNet (EmotiEffLib, formerly
HSEmotion) read CREMA-D faces better than today's face path
(MediaPipe 52 blendshapes -> served logistic head in crema_heads_v1.json)?

Per clip (same frame sampling as the served path: 5 fps, first 30 s):
  * MediaPipe FaceLandmarker finds the face -> 52 blendshapes per frame
  * the face is cropped from the landmarks (square, 25% margin) and fed to
    EmotiEffLib enet_b0_8_best_vgaf (ONNX, Apache-2.0) -> 1280 features + 8 scores

Compared on the same clips and actors:
  served_head        today's frozen face head on blendshape mean/std (104 values)
  eff_zero_shot      EmotiEffLib's own label (mean scores over frames; contempt
                     and surprise are not CREMA-D labels, so the best of the six is used)
  eff_head           our usual logistic head on EmotiEffLib features (mean + std)
  eff_plus_blend     the same head on EmotiEffLib features + blendshape features

Rules: protocol v2 (training/final_candidate.py). Head C chosen by actor-grouped
3-fold CV on TRAIN actors only; validation and fusion_train actors are scored
for the report; the locked TEST actors are never downloaded or opened.

  python scripts/face_bakeoff.py extract --root DATA [--limit N]
  python scripts/face_bakeoff.py score   --root DATA
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.crema import LABELS, save_json  # noqa: E402

EFF_MODEL = "enet_b0_8_best_vgaf"
# EmotiEffLib 8-class order -> our label (None = no CREMA-D counterpart).
EFF_CLASSES = ["angry", None, "disgust", "fear", "happy", "neutral", "sad", None]
FPS = 5           # same as the served upload path
MAX_SECONDS = 30
MARGIN = 0.25


def load_manifest(root: Path) -> list:
    rows = json.loads((root / "manifest.json").read_text())["rows"]
    if any(row["split"] == "test" for row in rows):
        raise ValueError("Manifest contains locked test clips")
    return rows


def crop_face(image: np.ndarray, landmarks) -> np.ndarray:
    """Square crop around the MediaPipe face landmarks, with a margin."""
    h, w = image.shape[:2]
    xs = np.array([p.x for p in landmarks]) * w
    ys = np.array([p.y for p in landmarks]) * h
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * MARGIN)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return image[y0:y1, x0:x1]


def extract(root: Path, limit: int = 0) -> None:
    import mediapipe as mp
    from PIL import Image
    from emotiefflib.facial_analysis import EmotiEffLibRecognizer
    from src.faceexpression.mediapipe_analyzer import lease_landmarker
    from src.core import crema_heads

    names = crema_heads._load()["face_feature_names"]   # served feature order
    recognizer = EmotiEffLibRecognizer(engine="onnx", model_name=EFF_MODEL)
    rows = load_manifest(root)[: limit or None]
    cache = root / "features" / "face"
    cache.mkdir(parents=True, exist_ok=True)
    with lease_landmarker() as landmarker:
        for i, row in enumerate(rows, 1):
            target = cache / f"{row['id']}.npz"
            if target.exists():
                continue
            started = time.perf_counter()
            blend, crops, frames = [], [], 0
            with tempfile.TemporaryDirectory() as directory:
                subprocess.run(["ffmpeg", "-v", "error", "-i", str(root / "VideoFlash" / f"{row['id']}.flv"),
                                "-t", str(MAX_SECONDS), "-vf", f"fps={FPS}",
                                str(Path(directory) / "%05d.jpg")],
                               check=True, capture_output=True, timeout=120)
                for frame in sorted(Path(directory).glob("*.jpg")):
                    frames += 1
                    with Image.open(frame) as im:
                        rgb = np.array(im.convert("RGB"))
                    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if not result.face_blendshapes:
                        continue
                    scores = {x.category_name: x.score for x in result.face_blendshapes[0]}
                    blend.append([scores[n] for n in names])
                    crop = crop_face(rgb, result.face_landmarks[0])
                    if crop.size:
                        crops.append(crop)
            if crops:
                feats = recognizer.extract_features(crops)
                _, probs = recognizer.classify_emotions(feats, logits=False)
                eff = np.concatenate([feats.mean(0), feats.std(0)]).astype(np.float32)
                eff_probs = probs.mean(0).astype(np.float32)
            else:
                eff, eff_probs = np.zeros(0, np.float32), np.zeros(0, np.float32)
            meta = {"frames": frames, "faces": len(blend), "crops": len(crops),
                    "seconds": time.perf_counter() - started}
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, blend=np.asarray(blend, np.float32).reshape(-1, 52), eff=eff,
                         eff_probs=eff_probs, meta=np.array(json.dumps(meta)))
            temporary.replace(target)
            if i % 200 == 0 or i == len(rows):
                print(f"face: {i}/{len(rows)} ({meta['seconds']:.2f}s last clip)", flush=True)
    print("face: extraction complete", flush=True)


def score(root: Path, output: Path) -> dict:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.core import crema_heads
    from training.final_candidate import screen_v2
    from training.regression_followup import summarize

    rows = load_manifest(root)
    data = {}
    for row in rows:
        d = np.load(root / "features" / "face" / f"{row['id']}.npz")
        blend = d["blend"]
        data[row["id"]] = {
            "blend": np.concatenate([blend.mean(0), blend.std(0)]) if len(blend) else None,
            "eff": d["eff"] if d["eff"].size else None,
            "eff_probs": d["eff_probs"] if d["eff_probs"].size else None,
            "seconds": json.loads(str(d["meta"]))["seconds"]}

    def served(item):
        if item["blend"] is None:
            return "abstain"
        probs = crema_heads._shift_sad(crema_heads._predict("face", item["blend"]),
                                       crema_heads._load()["sad_offsets"]["face"])
        return LABELS[int(np.argmax(probs))]

    def zero_shot(item):
        if item["eff_probs"] is None:
            return "abstain"
        best = max((p, label) for p, label in zip(item["eff_probs"], EFF_CLASSES) if label)
        return best[1]

    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "fusion_train", "validation")}
    gold = {s: [r["face_gold"] for r in v] for s, v in splits.items()} if "face_gold" in rows[0] else None
    if gold is None:
        raise ValueError("manifest has no face_gold labels; re-run scripts/voice_bakeoff.py prepare")
    results = {}
    for name, fn in (("served_head", served), ("eff_zero_shot", zero_shot)):
        results[name] = {s: summarize(gold[s], [fn(data[r["id"]]) for r in splits[s]])
                         for s in ("validation", "fusion_train")}

    def vector(item, kind):
        if item["eff"] is None or item["blend"] is None:
            return None
        return item["eff"] if kind == "eff" else np.concatenate([item["eff"], item["blend"]])

    for kind, name in (("eff", "eff_head"), ("both", "eff_plus_blend")):
        train = [r for r in splits["train"] if len(r["face_gold"]) == 1
                 and vector(data[r["id"]], kind) is not None]
        x = np.stack([vector(data[r["id"]], kind) for r in train])
        y = np.asarray([r["face_gold"][0] for r in train])
        actors = np.asarray([r["actor"] for r in train])
        folds = list(GroupKFold(n_splits=3).split(x, y, groups=actors))
        trials = []
        for c in (0.001, 0.01, 0.1, 1.0):
            oof = np.empty(len(y), dtype=object)
            for tr, held in folds:
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=c, class_weight="balanced", max_iter=5000, random_state=20261002))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(x[tr], y[tr])
                oof[held] = model.predict(x[held])
            trials.append({"C": c, "cv_macro_f1": summarize([[v] for v in y], list(oof))["macro_f1_unique"]})
        best_c = max(trials, key=lambda t: t["cv_macro_f1"])["C"]
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=best_c, class_weight="balanced", max_iter=5000, random_state=20261002))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x, y)

        def predict(r, model=model, kind=kind):
            v = vector(data[r["id"]], kind)
            return "abstain" if v is None else model.predict(v.reshape(1, -1))[0]
        results[name] = {s: summarize(gold[s], [predict(r) for r in splits[s]])
                         for s in ("validation", "fusion_train")}
        results[name]["cv"] = {"trials": trials, "selected_C": best_c}

    for name, entry in results.items():
        entry["screen_vs_served"] = {s: screen_v2(entry[s], results["served_head"][s])
                                     for s in ("validation", "fusion_train")}
    report = {"protocol": "v2 (training/final_candidate.py)", "model": EFF_MODEL,
              "median_seconds_per_clip": float(np.median([d["seconds"] for d in data.values()])),
              "results": results}
    save_json(output, report)
    print(f"\n{'model':<16} {'val acc':>8} {'val F1':>7} {'sad rec':>8} {'ft acc':>7} {'ft F1':>6}  v2 (val, ft)")
    for name, e in results.items():
        v, f = e["validation"], e["fusion_train"]
        s = e["screen_vs_served"]
        print(f"{name:<16} {v['accuracy_unique']:>8.3f} {v['macro_f1_unique']:>7.3f} "
              f"{v['recall_unique']['sad']:>8.3f} {f['accuracy_unique']:>7.3f} {f['macro_f1_unique']:>6.3f}  "
              f"{'Y' if s['validation']['passes'] else 'n'}{'Y' if s['fusion_train']['passes'] else 'n'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["extract", "score"])
    parser.add_argument("--root", type=Path, default=Path("data/voice_bakeoff"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("docs/evaluation/face_bakeoff.json"))
    args = parser.parse_args()
    if args.step == "extract":
        extract(args.root, args.limit)
    else:
        score(args.root, args.output)


if __name__ == "__main__":
    main()
