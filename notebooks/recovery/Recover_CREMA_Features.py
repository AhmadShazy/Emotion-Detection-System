# Resume feature extraction, verify all development clips, then fit classifiers.
# Keep this cell in place. It also works if the earlier extraction cell is missing.
import json, os, pathlib, subprocess, sys
WORK = pathlib.Path('/content/emotion_accuracy')
if not (WORK / 'training/features.py').is_file():
    raise RuntimeError('Runtime files are missing. Run the notebook setup and download cells first.')
os.chdir(WORK)
DATA = globals().get('DATA', 'data/crema_full')
recovery_source = r'''
"""Resume development features and refuse to train on an incomplete cache."""
import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from training.crema import digest


def feature_status(root):
    """Check every expected development clip; reserved test clips are excluded."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Dataset manifest is missing. Run the notebook setup and download cells first.")
    manifest = json.loads(manifest_path.read_text())
    rows = [row for row in manifest["rows"] if row["split"] != "test"]
    if not rows:
        raise ValueError("No development clips in the manifest")
    cache = root / "features"
    signature_path = cache / "signature.json"
    if signature_path.exists():
        signature = json.loads(signature_path.read_text())
        if signature.get("manifest_sha256") != digest(manifest_path):
            raise ValueError("Feature cache and manifest differ; do not mix experiments")
    missing, invalid, ready = [], [], 0
    for row in rows:
        path = cache / (row["id"] + ".npz")
        if not path.is_file():
            missing.append(row["id"])
            continue
        try:
            with np.load(path, allow_pickle=False) as record:
                for name, size in [("voice", 768), ("face", 104)]:
                    values = record[name]
                    if values.shape != (size,) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {name} feature shape or values")
                metadata = json.loads(str(record["metadata"]))
                if not isinstance(metadata, dict) or metadata.get("id") != row["id"]:
                    raise ValueError("Feature/sample ID mismatch")
                if not {"voice_state", "face_state", "fusion_prediction"}.issubset(metadata):
                    raise ValueError("Baseline prediction metadata is incomplete")
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as error:
            invalid.append({"id": row["id"], "reason": str(error)})
        else:
            ready += 1
    if ready and not signature_path.is_file():
        raise ValueError("Feature signature is missing; cached features cannot be verified")
    return {"expected": len(rows), "ready": ready, "missing": missing, "invalid": invalid}


def require_complete(root):
    status = feature_status(root)
    if status["invalid"]:
        first = status["invalid"][0]
        raise RuntimeError(f"Invalid feature cache: {first['id']}: {first['reason']}. "
                           "Training stopped; existing files were preserved.")
    if status["missing"]:
        raise RuntimeError(f"Feature extraction is incomplete: {status['ready']}/{status['expected']} "
                           f"ready; {len(status['missing'])} missing, starting with {status['missing'][0]}. "
                           "Run the feature recovery cell before training.")
    return status


def run_stage(arguments, log_path):
    """Stream progress and preserve the first failing stage's output for diagnosis."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        heading = "\nRunning: " + " ".join(map(str, arguments)) + "\n"
        print(heading, end="", flush=True)
        log.write(heading)
        log.flush()
        with subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
        if code != 0:
            raise RuntimeError(f"Stage {arguments[3]} stopped with exit code {code}. "
                               f"See {log_path} for the original error. Later stages were not started.")


def recover(root, device="cuda", fit=False):
    root = Path(root)
    status = feature_status(root)
    print(f"Feature cache: {status['ready']}/{status['expected']} valid; "
          f"{len(status['missing'])} missing; {len(status['invalid'])} invalid.", flush=True)
    if status["invalid"]:
        require_complete(root)
    log = root / "recovery.log"
    if status["missing"]:
        print("First missing clip:", status["missing"][0], flush=True)
        manifest = json.loads((root / "manifest.json").read_text())
        # Reuse checksum-verified media and the extractor's original signature.
        run_stage([sys.executable, "-u", "-m", "training.crema", "--root", str(root),
                   "--per-actor", str(manifest["per_actor"]), "--download-media"], log)
        run_stage([sys.executable, "-u", "-m", "training.features", "--root", str(root),
                   "--device", device], log)
    status = require_complete(root)
    print(f"All {status['expected']} development feature files verified. Test clips excluded.", flush=True)
    if fit:
        run_stage([sys.executable, "-u", "-m", "training.fit", "--root", str(root)], log)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/crema_full"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--fit", action="store_true", help="Fit only after every development feature passes")
    options = parser.parse_args()
    recover(options.root, options.device, options.fit)
'''
compile(recovery_source, 'training/recovery.py', 'exec')
pathlib.Path('training/recovery.py').write_text(recovery_source, encoding='utf-8')

# Restore the console helper omitted from the first notebook bundle.
pathlib.Path('src/core/console.py').write_text('''import sys
_configured = False
def enable_utf8_console():
    global _configured
    if _configured:
        return
    for stream_name in ('stdout', 'stderr'):
        reconfigure = getattr(getattr(sys, stream_name, None), 'reconfigure', None)
        if reconfigure is not None:
            try:
                reconfigure(encoding='utf-8', errors='replace')
            except Exception:
                pass
    _configured = True
''', encoding='utf-8')


def run_checked(arguments):
    with subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait() != 0:
            raise RuntimeError('Recovery stopped. Read the first error above or data/crema_full/recovery.log. '
                               'Training/export must wait until recovery succeeds.')

run_checked([sys.executable, '-u', '-m', 'training.recovery', '--root', DATA,
             '--device', 'cuda', '--fit'])
report = json.loads(pathlib.Path(DATA, 'results/validation.json').read_text())
import pandas as pd
display(pd.DataFrame({name: {metric: values[metric] for metric in
    ['examples', 'accuracy_unique', 'macro_f1_unique', 'abstentions']}
    for name, values in report['validation'].items()}).T)
print('FULL-DATA VALIDATION ONLY. Final test actors remain locked. No serving model changed.')
