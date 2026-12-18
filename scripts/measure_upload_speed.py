"""
scripts/measure_upload_speed.py
===============================
FYP 2 Phase 4, flaw #16: can the upload transcription be made faster without
hurting accuracy?

Background
----------
Uploads (/analyze/voice and /analyze/video) transcribe with openai-whisper
"base" and beam_size=5 (ASR_BEAM_SIZE in src/core/config.py). A global lock
(_WHISPER_LOCK in src/interactive_modes.py) runs one transcription at a time.
The lock MUST stay: without it two users' transcripts can mix (see the
comment above _WHISPER_LOCK). So the only safe speed lever is how long one
transcription takes, mainly the beam size.

The faster-whisper "base" int8 swap was already measured (src/core/config.py
comment, docs/evaluation/asr_validation.json): 8.1% word error rate vs 2.3%
for the current setting, so it is not tried again here.

What this script does
---------------------
Runs the current upload model (openai-whisper base, float32, CPU) on the
same 30 CREMA-D VALIDATION clips as training/asr.py, once per beam size,
and reports word error rate (WER) and time per clip.

Decision rule (fixed BEFORE measuring)
--------------------------------------
A smaller beam replaces the current beam 5 only if BOTH hold:
  1. WER rises by at most 1.0 percentage point over beam 5, and
  2. the median time per clip drops by at least 25%.
Otherwise beam 5 stays. The locked test set is never loaded.

Run (laptop, from the repo root, models already downloaded):
    python scripts/measure_upload_speed.py --root data/crema_pilot \
        --out ../EDS-eval-out/upload_speed.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.asr import word_errors          # same WER code as before
from training.crema import digest, save_json

BEAMS = [5, 2, 1]               # 5 = current setting, first = baseline
MAX_WER_RISE = 0.010            # 1.0 percentage point
MIN_TIME_SAVING = 0.25          # 25% faster median


def load_validation_clips(root: Path):
    """The 30 validation clips and their scripted sentences, checksummed."""
    import soundfile as sf
    import torch
    import torchaudio

    manifest = json.loads((root / "asr_manifest.json").read_text())
    if manifest["manifest_sha256"] != digest(root / "manifest.json"):
        raise ValueError("ASR references and experiment manifest differ")
    rows = manifest["rows"]
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Only validation actors may be used here")

    waves = []
    for row in rows:
        path = root / row["audio"]["path"]
        if digest(path) != row["audio"]["sha256"]:
            raise ValueError(f"Audio changed since the manifest: {path}")
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = torch.from_numpy(samples.mean(axis=1))
        if rate != 16000:
            wave = torchaudio.functional.resample(wave, rate, 16000)
        waves.append(wave.numpy())
    return rows, waves


def measure(root: Path, out: Path, threads: int):
    import torch
    import whisper
    from whisper.normalizers import EnglishTextNormalizer
    from src.core.config import ASR_LANGUAGE, UPLOAD_ASR_MODEL
    from src.core.model_registry import WHISPER_CACHE

    torch.set_num_threads(threads)
    rows, waves = load_validation_clips(root)
    normalize = EnglishTextNormalizer()

    # Same model and options as process_voice_pipeline, only the beam varies.
    model = whisper.load_model(UPLOAD_ASR_MODEL, device="cpu",
                               download_root=WHISPER_CACHE)

    report = {
        "purpose": "Flaw #16: upload ASR beam size vs word error rate and time",
        "model": f"openai-whisper {UPLOAD_ASR_MODEL} float32 cpu",
        "examples": len(rows),
        "split": "validation",
        "threads": threads,
        "asr_manifest_sha256": digest(root / "asr_manifest.json"),
        "code_sha256": digest(__file__),
        "rule": {"max_wer_rise": MAX_WER_RISE, "min_time_saving": MIN_TIME_SAVING},
        "beams": {},
    }

    for beam in BEAMS:
        def transcribe(wave):
            return model.transcribe(
                wave, language=ASR_LANGUAGE, beam_size=beam, temperature=0.0,
                condition_on_previous_text=False, fp16=False,
            )["text"].strip()

        transcribe(waves[0])  # warm-up, not timed
        elapsed, errors, words, changed = [], 0, 0, 0
        hypotheses = []
        for row, wave in zip(rows, waves):
            started = time.perf_counter()
            hypothesis = transcribe(wave)
            elapsed.append(time.perf_counter() - started)
            e, w = word_errors(normalize(row["reference_text"]), normalize(hypothesis))
            errors += e
            words += w
            hypotheses.append({"id": row["id"], "hypothesis": hypothesis,
                               "word_errors": e, "seconds": elapsed[-1]})
        report["beams"][str(beam)] = {
            "wer": errors / words,
            "word_errors": errors,
            "reference_words": words,
            "median_seconds": float(np.median(elapsed)),
            "p95_seconds": float(np.percentile(elapsed, 95)),
            "predictions": hypotheses,
        }
        print(f"beam {beam}: WER {errors / words:.3%}, "
              f"median {np.median(elapsed):.2f}s", flush=True)

    # How many transcripts differ from the current beam-5 text at all.
    base = {p["id"]: p["hypothesis"] for p in report["beams"]["5"]["predictions"]}
    for beam, result in report["beams"].items():
        result["transcripts_changed_vs_beam5"] = sum(
            p["hypothesis"] != base[p["id"]] for p in result["predictions"])

    # Apply the fixed rule.
    current = report["beams"]["5"]
    passing = []
    for beam, result in report["beams"].items():
        if beam == "5":
            continue
        wer_rise = result["wer"] - current["wer"]
        saving = 1 - result["median_seconds"] / current["median_seconds"]
        result["wer_rise"] = wer_rise
        result["time_saving"] = saving
        result["passes"] = wer_rise <= MAX_WER_RISE and saving >= MIN_TIME_SAVING
        if result["passes"]:
            passing.append(int(beam))
    # Prefer the largest passing beam (closest to today's behaviour).
    report["decision"] = (f"beam {max(passing)}" if passing else "keep beam 5")
    print("Decision:", report["decision"])

    save_json(out, report)
    print("Saved", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/crema_pilot"))
    parser.add_argument("--out", type=Path, default=Path("upload_speed.json"))
    parser.add_argument("--threads", type=int, default=4)
    options = parser.parse_args()
    measure(options.root, options.out, options.threads)
