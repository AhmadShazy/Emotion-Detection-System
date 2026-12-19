"""
scripts/asr_bakeoff.py
======================
Speech-to-text check for the model bake-off (FYP 2, 19 Dec 2026).

Can SenseVoice-Small (one model: transcript + emotion tag) replace our two
Whisper paths? Scored on CREMA-D validation actors with the scripted sentence
as the reference, using the same word-error counting and Whisper English
normalizer as training/asr.py.

  * sensevoice     transcripts already cached by scripts/voice_bakeoff.py
                   (same single pass that gives the emotion tag), all clips
  * fw_tiny_int8   faster-whisper tiny int8, beam 5  (today's live path)
  * fw_base_int8   faster-whisper base int8, beam 5  (stand-in for today's upload
                   path; openai-whisper "base" weights could not be downloaded here)

The two Whisper runs use the same 30 clips as docs/evaluation/asr_validation.json
so its laptop numbers (openai-whisper base float32: WER 2.3%) stay comparable.

  python scripts/asr_bakeoff.py --root DATA
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.asr import word_errors  # noqa: E402
from training.crema import SENTENCES, save_json  # noqa: E402

PREVIOUS = Path("docs/evaluation/asr_validation.json")


def reference(clip_id: str) -> str:
    return SENTENCES[clip_id.split("_")[1]]


def sensevoice_text(raw: str) -> str:
    """Drop the <|en|><|ANGRY|><|Speech|><|woitn|> tags, keep the words."""
    return re.sub(r"<\|[^|]*\|>", "", raw).strip()


def score(pairs, normalize):
    errors = words = 0
    for ref, hyp in pairs:
        e, n = word_errors(normalize(ref), normalize(hyp))
        errors, words = errors + e, words + n
    return {"word_errors": errors, "reference_words": words, "wer": errors / words}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/evaluation/asr_bakeoff.json"))
    args = parser.parse_args()

    from whisper.normalizers import EnglishTextNormalizer
    normalize = EnglishTextNormalizer()
    rows = [r for r in json.loads((args.root / "manifest.json").read_text())["rows"]
            if r["split"] == "validation"]
    same30 = [p["id"] for p in json.loads(PREVIOUS.read_text())["models"]["upload_base_float32"]["predictions"]]

    sense = {}
    for r in rows:
        meta = json.loads(str(np.load(args.root / "features" / "sensevoice" / f"{r['id']}.npz")["meta"]))
        sense[r["id"]] = (sensevoice_text(meta["scores"]["raw"]), meta["seconds"])
    report = {"reference_scope": "CREMA-D scripted sentences, validation actors only",
              "normalization": "OpenAI Whisper EnglishTextNormalizer", "models": {}}
    report["models"]["sensevoice_all_validation"] = score(
        [(reference(i), t) for i, (t, _) in sense.items()], normalize) | {
        "clips": len(sense), "median_seconds": float(np.median([s for _, s in sense.values()]))}
    report["models"]["sensevoice_same30"] = score(
        [(reference(i), sense[i][0]) for i in same30], normalize) | {
        "clips": 30, "median_seconds": float(np.median([sense[i][1] for i in same30]))}

    import soundfile as sf
    from faster_whisper import WhisperModel
    for name, size in (("fw_tiny_int8_same30", "tiny"), ("fw_base_int8_same30", "base")):
        model = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=4)
        pairs, seconds = [], []
        for i in same30:
            wave, rate = sf.read(args.root / "AudioWAV" / f"{i}.wav", dtype="float32")
            assert rate == 16000
            started = time.perf_counter()
            segments, _ = model.transcribe(wave, language="en", beam_size=5, temperature=0,
                                           condition_on_previous_text=False, vad_filter=True)
            text = " ".join(s.text.strip() for s in segments).strip()
            seconds.append(time.perf_counter() - started)
            pairs.append((reference(i), text))
        report["models"][name] = score(pairs, normalize) | {
            "clips": 30, "median_seconds": float(np.median(seconds))}
    previous = json.loads(PREVIOUS.read_text())["models"]
    report["previous_laptop_run"] = {k: {x: v[x] for x in ("wer", "median_seconds")} for k, v in previous.items()}
    save_json(args.output, report)
    for name, value in report["models"].items():
        print(f"{name:<28} WER {value['wer']:.3f}  ({value['clips']} clips, median {value['median_seconds']:.2f}s)")
    print("previous laptop run:", report["previous_laptop_run"])


if __name__ == "__main__":
    main()
