"""
scripts/measure_face_confidence.py
==================================
Checks that face confidence means the same thing whichever face reader is
active (flaw #9), and re-fits RULE_CONFIDENCE_SCALE if the rules change.

"Means the same thing" here: confidence = the chance the face label is right.
For each clip it reads the face twice, once with the trained head and once
with the fallback rules, and compares the average confidence with the real
accuracy against the CREMA-D human face votes (a label counts as right when
it is one of the tied top votes, as in the other CREMA-D scripts).

  * fit on fusion_train actors (never seen by the face head),
  * report on validation actors,
  * never touches the locked test actors.

It also reports how often the face timeline agrees with the clip's label.

Usage (needs MediaPipe, ffmpeg and CREMA-D video under --root with the
manifest.json written by training/crema.py):

    python -m scripts.measure_face_confidence --root data/crema_full --per-actor 30

Writes docs/evaluation/face_confidence_calibration.json.
"""

import argparse
import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SPLITS = ("fusion_train", "validation")


def _blendshape_frames(video: Path, fps: int, landmarker) -> list:
    """Per-frame blendshape dicts (None where no face), as the upload path reads them."""
    import cv2
    import mediapipe as mp
    from src.faceexpression.mediapipe_analyzer import _scores
    frames = []
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-t", "30", "-i", str(video),
             "-vf", f"fps={fps}", "-q:v", "3", str(Path(directory) / "%05d.jpg")],
            check=True, capture_output=True, timeout=120,
        )
        for path in sorted(Path(directory).glob("*.jpg")):
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            frames.append(_scores(result.face_blendshapes[0]) if result.face_blendshapes else None)
    return frames


def _calibration_error(confidence, correct, bins=10) -> float:
    """Expected calibration error: average |confidence - accuracy| over 10 bins."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, float)
    error = 0.0
    for low in np.linspace(0, 1, bins, endpoint=False):
        mask = (confidence > low) & (confidence <= low + 1 / bins)
        if mask.any():
            error += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return float(error)


def _summary(confidence, correct) -> dict:
    return {"clips": len(correct),
            "accuracy": round(float(np.mean(correct)), 3),
            "mean_confidence": round(float(np.mean(confidence)), 3),
            "calibration_error": round(_calibration_error(confidence, correct), 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "crema_full")
    parser.add_argument("--per-actor", type=int, default=30)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "evaluation"
                        / "face_confidence_calibration.json")
    args = parser.parse_args()

    from src.core import crema_heads
    from src.core.config import UPLOAD_VIDEO_FPS
    from src.core.emotion_labels import family_of
    from src.faceexpression import mediapipe_analyzer as face

    manifest = json.loads((args.root / "manifest.json").read_text())
    groups = defaultdict(list)
    for row in manifest["rows"]:
        if row["split"] in SPLITS:
            groups[row["actor"]].append(row)
    rows = []
    for group in groups.values():
        group.sort(key=lambda r: hashlib.sha256(f"F9:{r['id']}".encode()).hexdigest())
        rows += group[:args.per_actor]

    readings = []
    with contextlib.redirect_stdout(io.StringIO()), face.lease_landmarker() as landmarker:
        for row in rows:
            path = args.root / row["video"]["path"]
            if not path.is_file():
                continue
            frames = _blendshape_frames(path, UPLOAD_VIDEO_FPS, landmarker)
            faces = [f for f in frames if f]
            if not faces:
                continue
            emotions = [face.classify_frame(f) for f in faces]
            smoothed = face._smooth(emotions, window=face._smoothing_window(UPLOAD_VIDEO_FPS))
            rule_label, top = Counter(smoothed).most_common(1)[0]
            labels, head_state = face._read_face(emotions, faces, len(faces), len(frames),
                                                 UPLOAD_VIDEO_FPS)
            readings.append({
                "split": row["split"], "gold": row["face_gold"],
                "rule_label": rule_label, "rule_share": top / len(smoothed),
                "head_label": head_state["emotion"], "head_confidence": head_state["confidence"],
                "timeline_agreement": float(np.mean(
                    [family_of(l) == family_of(head_state["emotion"]) for l in labels])),
                "rule_timeline_agreement": float(np.mean(
                    [family_of(l) == family_of(head_state["emotion"]) for l in smoothed])),
            })

    def rule_conf(r, scale):
        return scale * r["rule_share"] + (1 - scale) / len(face.RULE_LABELS)

    def right(r, key):
        return family_of(r[key]) in r["gold"]

    fit = [r for r in readings if r["split"] == "fusion_train"]
    best_scale = min(np.linspace(0, 1, 101), key=lambda s: abs(
        np.mean([rule_conf(r, s) for r in fit]) - np.mean([right(r, "rule_label") for r in fit])))

    report = {"dataset": "CREMA-D fusion_train (fit) and validation (report) actors; "
                         "locked test actors not used",
              "per_actor": args.per_actor, "fps": UPLOAD_VIDEO_FPS,
              "fitted_rule_confidence_scale": round(float(best_scale), 2),
              "served_rule_confidence_scale": face.RULE_CONFIDENCE_SCALE,
              "splits": {}}
    for split in SPLITS:
        subset = [r for r in readings if r["split"] == split]
        if not subset:
            continue
        report["splits"][split] = {
            "head": _summary([r["head_confidence"] for r in subset],
                             [right(r, "head_label") for r in subset]),
            "rules_frame_share": _summary([r["rule_share"] for r in subset],
                                          [right(r, "rule_label") for r in subset]),
            "rules_served": _summary([rule_conf(r, face.RULE_CONFIDENCE_SCALE) for r in subset],
                                     [right(r, "rule_label") for r in subset]),
            "timeline_agrees_with_label": {
                "rule_timeline": round(float(np.mean([r["rule_timeline_agreement"] for r in subset])), 3),
                "head_timeline": round(float(np.mean([r["timeline_agreement"] for r in subset])), 3),
            },
        }
    report["head_enabled"] = crema_heads.enabled()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
