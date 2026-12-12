"""Compare installed English ASR paths on fixed public validation recordings."""
import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np

from training.crema import digest, save_json


def word_errors(reference, hypothesis):
    """Word-level Levenshtein distance, including insertions and deletions."""
    reference, hypothesis = reference.split(), hypothesis.split()
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1], len(reference)


def evaluate(root, candidate_only=False):
    import torch
    import torchaudio
    import soundfile as sf
    import whisper
    from whisper.normalizers import EnglishTextNormalizer
    from faster_whisper import WhisperModel
    from src.core.model_registry import WHISPER_CACHE, FASTER_WHISPER_CACHE
    torch.set_num_threads(4)
    root = Path(root)
    manifest = json.loads((root / "asr_manifest.json").read_text())
    if manifest["manifest_sha256"] != digest(root / "manifest.json"):
        raise ValueError("ASR references and experiment manifest differ")
    rows = manifest["rows"]
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("ASR comparison requires validation actors only")
    waves = []
    for row in rows:
        path = root / row["audio"]["path"]
        if digest(path) != row["audio"]["sha256"]:
            raise ValueError("Audio changed since the official manifest")
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = torch.from_numpy(samples.mean(axis=1))
        if rate != 16000:
            wave = torchaudio.functional.resample(wave, rate, 16000)
        waves.append(wave.numpy())
    normalize = EnglishTextNormalizer()
    report = {"dataset": "CREMA-D", "dataset_revision": manifest["dataset_revision"],
              "asr_manifest_sha256": digest(root / "asr_manifest.json"),
              "code_sha256": digest(__file__), "examples": len(rows),
              "actors": sorted({row["actor"] for row in rows}),
              "normalization": "OpenAI Whisper EnglishTextNormalizer, identical for both paths",
              "reference_scope": "Scripted sentences, not manually verified conversational speech",
              "device": "cpu", "threads": 4, "models": {},
              "versions": {name: importlib.metadata.version(name) for name in
                  ["openai-whisper", "faster-whisper", "torch", "ctranslate2"]}}
    if candidate_only:
        previous = json.loads((root / "results/asr_validation.json").read_text())
        if previous["asr_manifest_sha256"] != report["asr_manifest_sha256"]:
            raise ValueError("Candidate must use the same ASR references as the baseline")
        previous["candidate_code_sha256"] = report["code_sha256"]
        report = previous
    variants = ["candidate_base_int8"] if candidate_only else ["live_tiny_int8", "upload_base_float32"]
    for kind in variants:
        if kind != "upload_base_float32":
            model = WhisperModel("base" if kind == "candidate_base_int8" else "tiny", device="cpu", compute_type="int8",
                                 cpu_threads=4, download_root=FASTER_WHISPER_CACHE, local_files_only=True)
            def transcribe(wave):
                segments, _ = model.transcribe(wave, language="en", beam_size=5,
                    temperature=0, condition_on_previous_text=False, vad_filter=True)
                return " ".join(segment.text.strip() for segment in segments).strip()
        else:
            model = whisper.load_model("base", device="cpu", download_root=WHISPER_CACHE)
            def transcribe(wave):
                return model.transcribe(wave, language="en", beam_size=5, temperature=0,
                    condition_on_previous_text=False, fp16=False)["text"].strip()
        transcribe(waves[0])  # Unscored warm-up, excluded from latency statistics.
        predictions, elapsed = [], []
        for row, wave in zip(rows, waves):
            started = time.perf_counter()
            hypothesis = transcribe(wave)
            elapsed.append(time.perf_counter() - started)
            reference = normalize(row["reference_text"])
            normalized = normalize(hypothesis)
            errors, words = word_errors(reference, normalized)
            predictions.append({"id": row["id"], "actor": row["actor"],
                "reference": row["reference_text"], "hypothesis": hypothesis,
                "normalized_reference": reference, "normalized_hypothesis": normalized,
                "word_errors": errors, "reference_words": words, "seconds": elapsed[-1]})
            print(f"{kind}: {len(predictions)}/{len(rows)}", flush=True)
        errors = sum(p["word_errors"] for p in predictions)
        words = sum(p["reference_words"] for p in predictions)
        report["models"][kind] = {"word_errors": errors, "reference_words": words,
            "wer": errors / words, "median_seconds": float(np.median(elapsed)),
            "p95_seconds": float(np.percentile(elapsed, 95)), "predictions": predictions}
        save_json(root / "results/asr_validation.json", report)
        del model
    print(json.dumps({name: {k: v for k, v in value.items() if k != "predictions"}
                      for name, value in report["models"].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/crema_pilot"))
    parser.add_argument("--candidate-only", action="store_true", help="Append a cached faster-whisper base comparison to the baseline report")
    options = parser.parse_args()
    evaluate(options.root, options.candidate_only)
