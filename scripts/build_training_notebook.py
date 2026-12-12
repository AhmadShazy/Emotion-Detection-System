"""Package a reviewable, self-contained Colab notebook; never include secrets/data."""
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    paths = sorted((ROOT / "training").glob("*.py")) + [ROOT / "training/requirements-colab.txt"]
    paths += [ROOT / name for name in [
        "src/__init__.py", "src/core/__init__.py", "src/core/config.py",
        "src/core/emotion_scores.py", "src/core/speechbrain_compat.py", "src/core/console.py",
        "src/core/model_registry.py",
        "src/faceexpression/__init__.py", "src/faceexpression/mediapipe_analyzer.py",
        "src/video/__init__.py", "src/video/ingest.py", "src/streaming/emotion_state_manager.py",
        "src/streaming/unified_pipeline.py", "src/streaming/llm_adapter.py",
        "tests/test_training_pipeline.py", "tests/test_training_recovery.py"]]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), (2026, 10, 2, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    payload = buffer.getvalue()
    cells = []
    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "source": text.splitlines(True),
                      "execution_count": None, "outputs": []})
    markdown("""# Emotion model improvement — Ahmad Sheraz
This notebook downloads **public CREMA-D** data, measures the current voice/face/AV-fusion models,
and trains experimental six-class classifiers using the existing feature extractors.

Use a free **T4 GPU** runtime. No paid service, account token, or Drive mount is needed.
Run the cells in order. Stop if a cell fails; rerunning completed stages reuses verified files.

The default pilot uses 12 clips per actor. It is a workflow/validation experiment, not a final
accuracy claim. Set `PER_ACTOR = 0` and choose a new data folder for the full study.
49 actors fit modality heads; 12 different actors fit fusion; 15 select hyperparameters;
15 remain locked for final testing. Test media are not downloaded or evaluated here.

Labels are separate human voice, face, and audiovisual perception ratings. Ties remain visible
in set-valued evaluation but are excluded from hard-label training and macro F1.
CREMA-D has no surprise class. Repeated sentence meanings are not labeled for text emotion:
this run does not establish text or three-way fusion accuracy.

Source: https://github.com/CheyneyComputerScience/CREMA-D
Dataset license: Open Database License; contents: Database Contents License.
The authors request that users fill their access form linked in the repository.
The notebook retains LICENSE.txt and source identifiers; it does not submit personal information.
""")
    code("""# Unpack only the reviewed experiment source bundled with this notebook.
import base64, hashlib, io, json, os, pathlib, zipfile
SOURCE_ARCHIVE = """ + repr(base64.b64encode(payload).decode()) + "\n" +
         "SOURCE_SHA256 = " + repr(hashlib.sha256(payload).hexdigest()) + "\n" + """source_bytes = base64.b64decode(SOURCE_ARCHIVE)
assert hashlib.sha256(source_bytes).hexdigest() == SOURCE_SHA256
WORK = pathlib.Path('/content/emotion_accuracy')
WORK.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(source_bytes)) as archive:
    for name in archive.namelist():
        target = (WORK / name).resolve()
        assert target.is_relative_to(WORK.resolve())
    archive.extractall(WORK)
os.chdir(WORK)
print('Experiment source ready:', SOURCE_SHA256)
""")
    code("""# Install experiment dependencies in this temporary Colab environment.
import subprocess, sys
def run_checked(arguments):
    with subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait() != 0:
            raise RuntimeError(f'Experiment step failed: {arguments}')
run_checked([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'training/requirements-colab.txt'])
print('Dependencies installed. The application on your laptop is unchanged.')
""")
    code("""# Check compute and record the environment. No paid upgrade is requested.
import importlib.metadata
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Select Runtime > Change runtime type > T4 GPU, then reconnect and rerun.')
PER_ACTOR = 12  # 12 = pilot; 0 = complete corpus (longer download and extraction)
DATA = 'data/crema_pilot' if PER_ACTOR else 'data/crema_full'
versions = {name: importlib.metadata.version(name) for name in
            ['torch', 'torchaudio', 'speechbrain', 'transformers', 'mediapipe', 'scikit-learn']}
print('GPU:', torch.cuda.get_device_name(0))
print(versions)
run_checked([sys.executable, '-m', 'pytest', '-q', 'tests/test_training_pipeline.py',
             'tests/test_training_recovery.py'])
""")
    code("""# Download official metadata and checksum-verified media for development actors only.
run_checked([sys.executable, '-u', '-m', 'training.crema', '--root', DATA,
                '--per-actor', str(PER_ACTOR), '--download-media'])
pathlib.Path(DATA, 'environment.json').write_text(json.dumps(versions, indent=2))
""")
    code("""# Resume frozen features, then verify every development cache file.
run_checked([sys.executable, '-u', '-m', 'training.recovery', '--root', DATA,
                '--device', 'cuda'])
""")
    code("""# Recover any missing features before training and validation.
run_checked([sys.executable, '-u', '-m', 'training.recovery', '--root', DATA,
             '--device', 'cuda', '--fit'])
report = json.loads(pathlib.Path(DATA, 'results/validation.json').read_text())
import pandas as pd
display(pd.DataFrame({name: {metric: values[metric] for metric in
    ['examples', 'accuracy_unique', 'macro_f1_unique', 'abstentions']}
    for name, values in report['validation'].items()}).T)
print('Validation results only. The final test set is still locked; serving models are unchanged.')
""")
    code("""# Save results AND reusable feature caches before the temporary runtime expires.
import shutil
export = pathlib.Path('/content/emotion_accuracy_results.zip')
with zipfile.ZipFile(export, 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ['manifest.json', 'split_report.json', 'LICENSE.txt', 'environment.json']:
        archive.write(pathlib.Path(DATA, name), name)
    for folder in ['results', 'features']:
        for path in sorted(pathlib.Path(DATA, folder).rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(DATA))
print('Results saved:', export, 'bytes:', export.stat().st_size)
from google.colab import files
files.download(str(export))
""")
    markdown("""## What comes next
Compare each classifier to its current baseline and compare fusion to voice alone, face alone,
and equal averaging using the same audiovisual references. Validation gains are preliminary.
After selecting and freezing the final full-data experiment, perform one independent test and CPU
latency/contract checks before integrating weights. Keep the current model when the candidate fails.

Text continues to use the separately measured GoEmotions benchmark. A separate 30-clip ASR
comparison is recorded in docs/PUBLIC_DATA_TRAINING.md; broader conversational testing remains.
Surprise and realistic three-way conversational fusion need an
additional dataset. Later, obtain independently labeled English recordings from the intended
microphone/camera setup for a domain check.
""")
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "colab": {"name": "Emotion_Accuracy_Colab.ipynb", "provenance": []},
        "accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}}, "cells": cells}
    for i, cell in enumerate(cells):
        cell["id"] = f"emotion-stage-{i:02d}"
    destination = ROOT / "notebooks/Emotion_Accuracy_Colab.ipynb"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    build()
