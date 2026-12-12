"""One-time final test on the 1,229 locked CREMA-D test actors.

Stages:
  prepare  - copy the audited manifest's test rows into a separate data root,
             download and checksum-verify only their media. No scoring.
  extract  - run the unchanged training/features.py extractor on those rows.
             The rows are relabelled split="final_test" in the separate root's
             manifest only, so the extractor code (and its SHA256) is identical
             to the development extraction. No scoring.
  evaluate - refuses to run unless a frozen candidate file exists, and refuses
             to run twice. Scores the frozen candidates and the original serving
             rules once and writes the report.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from training.crema import LABELS, digest, fetch_media, save_json

SOURCE_ROOT = Path("data/colab_crema_full")
TEST_ROOT = Path("data/crema_final_test")
FROZEN = Path("data/crema_final_candidate/frozen.json")


def prepare(source=SOURCE_ROOT, root=TEST_ROOT):
    source, root = Path(source), Path(root)
    manifest = json.loads((source / "manifest.json").read_text())
    rows = [dict(row, split="final_test") for row in manifest["rows"] if row["split"] == "test"]
    if len(rows) != 1229:
        raise ValueError(f"Expected 1,229 locked test clips; got {len(rows)}")
    root.mkdir(parents=True, exist_ok=True)
    test_manifest = dict(manifest, rows=rows, derived_from_sha256=digest(source / "manifest.json"),
                         note="Locked test rows only; split relabelled so the unchanged extractor accepts them")
    target = root / "manifest.json"
    if target.exists() and json.loads(target.read_text()) != test_manifest:
        raise ValueError("Existing final-test manifest differs; refusing to overwrite")
    save_json(target, test_manifest)
    fetch_media(root, test_manifest, ["final_test"])
    print(f"Final-test media verified for {len(rows)} clips. No predictions scored.", flush=True)


def extract(root=TEST_ROOT, device="cpu"):
    from training.features import extract as run_extract
    run_extract(Path(root), device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "extract", "evaluate"])
    parser.add_argument("--root", type=Path, default=TEST_ROOT)
    options = parser.parse_args()
    if options.stage == "prepare":
        prepare(root=options.root)
    elif options.stage == "extract":
        extract(options.root)
    else:
        from training.final_evaluate import evaluate
        evaluate(options.root)


if __name__ == "__main__":
    main()
