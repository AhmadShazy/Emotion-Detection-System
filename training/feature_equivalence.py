"""Check that local CPU extraction with today's rules reproduces the Colab features.

The final candidate only reads the voice embedding, the face blendshape
statistics, whether a face was found and the face coverage. The rule files that
changed after the Colab extraction (face rules, fusion rules, voice-state
builder) only shape the stored *baseline* labels. This check re-extracts a
fixed sample of validation clips (never test clips) and compares both.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from training.crema import digest, fetch_media, save_json

SOURCE = Path("data/colab_crema_full")
SCRATCH = Path("data/crema_equivalence_check")
RESULT = Path("docs/evaluation/crema_feature_equivalence.json")


def sample_rows(manifest, count):
    rows = [row for row in manifest["rows"] if row["split"] == "validation"]
    rows.sort(key=lambda row: hashlib.sha256(f"EQUIV:{row['id']}".encode()).hexdigest())
    return [dict(row, split="equivalence_check") for row in rows[:count]]


def run(count=30):
    from training.features import extract
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    rows = sample_rows(manifest, count)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    scratch_manifest = dict(manifest, rows=rows, derived_from_sha256=digest(SOURCE / "manifest.json"))
    save_json(SCRATCH / "manifest.json", scratch_manifest)
    fetch_media(SCRATCH, scratch_manifest, ["equivalence_check"])
    extract(SCRATCH, "cpu")
    clips, worst = [], {"voice": 0.0, "face": 0.0, "coverage": 0.0}
    baseline_changes = {"voice": 0, "face": 0, "fusion": 0}
    for row in rows:
        loaded = {}
        for name, root in [("colab", SOURCE), ("local", SCRATCH)]:
            with np.load(root / "features" / (row["id"] + ".npz"), allow_pickle=False) as record:
                loaded[name] = {"voice": record["voice"], "face": record["face"],
                                "meta": json.loads(str(record["metadata"]))}
        a, b = loaded["colab"], loaded["local"]
        face_a, face_b = a["meta"]["face_state"], b["meta"]["face_state"]
        same_face_found = (face_a is None) == (face_b is None)
        coverage = abs((face_a or {}).get("reliability", 0) - (face_b or {}).get("reliability", 0))
        voice_cos = float(np.dot(a["voice"], b["voice"]) /
                          (np.linalg.norm(a["voice"]) * np.linalg.norm(b["voice"])))
        voice_diff = float(np.max(np.abs(a["voice"] - b["voice"])))
        face_diff = float(np.max(np.abs(a["face"] - b["face"])))
        worst["voice"] = max(worst["voice"], voice_diff)
        worst["face"] = max(worst["face"], face_diff)
        worst["coverage"] = max(worst["coverage"], coverage)
        changes = {
            "voice": a["meta"]["voice_state"]["emotion"] != b["meta"]["voice_state"]["emotion"],
            "face": (face_a or {}).get("emotion") != (face_b or {}).get("emotion"),
            "fusion": a["meta"]["fusion_prediction"] != b["meta"]["fusion_prediction"]}
        for key, changed in changes.items():
            baseline_changes[key] += int(changed)
        clips.append({"id": row["id"], "voice_cosine": voice_cos, "voice_max_abs_diff": voice_diff,
                      "face_max_abs_diff": face_diff, "same_face_found": same_face_found,
                      "coverage_abs_diff": coverage, "baseline_label_changed": changes})
    report = {"purpose": "Colab GPU features (old rules) vs local CPU features (current rules)",
              "clips": len(clips), "split_sampled": "validation", "test_clips_used": False,
              "worst_max_abs_diff": worst,
              "minimum_voice_cosine": min(c["voice_cosine"] for c in clips),
              "all_same_face_found": all(c["same_face_found"] for c in clips),
              "baseline_label_changes": baseline_changes, "per_clip": clips}
    save_json(RESULT, report)
    print(json.dumps({k: v for k, v in report.items() if k != "per_clip"}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    run(parser.parse_args().count)
