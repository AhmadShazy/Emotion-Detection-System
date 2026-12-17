"""
scripts/measure_live_upload_drift.py
====================================
Measures how far the live path and the upload path drift apart, and what it
would cost to close each gap (flaw #10). Read-only: it changes no setting and
writes one JSON report.

Three checks, all on CREMA-D VALIDATION clips (never the locked test actors):

  face   For each clip, frames are decoded at the live rate and at the upload
         rate, and both sets go through the same face reading the live call
         uses. Reports how often the two labels agree, accuracy against the
         human face labels at each rate, and MediaPipe time per clip.

  ser    Times the voice-emotion model on audio of growing length, to show
         what reading the whole clip (the old upload behaviour) costs against
         reading only the last SER_MAX_SECONDS.

  asr    Optional (--asr). Times live ASR (faster-whisper LIVE_ASR_MODEL) and
         upload ASR (openai-whisper UPLOAD_ASR_MODEL) on the same audio at
         several turn lengths. Accuracy (word error rate) for both is already
         recorded in docs/evaluation/asr_validation.json.

Usage (needs the models and data/crema_pilot media, so run on the laptop):

    python -m scripts.measure_live_upload_drift --limit 60 --asr
"""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _quiet():
    """The analysers print a line per call; keep the report readable."""
    return contextlib.redirect_stdout(io.StringIO())


def _frames(video_path: Path, fps: int) -> list:
    """Decodes a clip at `fps` into JPEG bytes, the same way ingest.py does."""
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-t", "30", "-i", str(video_path),
             "-vf", f"fps={fps}", "-q:v", "3", str(Path(directory) / "%05d.jpg")],
            check=True, capture_output=True, timeout=120,
        )
        return [p.read_bytes() for p in sorted(Path(directory).glob("*.jpg"))]


def measure_face(rows, root: Path, live_fps: int, upload_fps: int) -> dict:
    from src.faceexpression.mediapipe_analyzer import analyze_jpeg_frames

    clips, live_s, upload_s = [], [], []
    # Warm MediaPipe up once, unscored, so the first timed pass does not pay
    # the start-up cost and look slower than the second.
    for row in rows:
        path = root / row["video"]["path"]
        if path.is_file():
            with _quiet():
                analyze_jpeg_frames(_frames(path, upload_fps))
            break
    for index, row in enumerate(rows):
        path = root / row["video"]["path"]
        if not path.is_file():
            continue
        result = {"id": row["id"], "gold": row.get("face_gold", [])}
        passes = [("live", live_fps, live_s), ("upload", upload_fps, upload_s)]
        if index % 2:
            passes.reverse()   # alternate order so neither rate is always first
        for name, fps, timings in passes:
            jpegs = _frames(path, fps)
            started = time.perf_counter()
            with _quiet():
                state = analyze_jpeg_frames(jpegs)
            timings.append(time.perf_counter() - started)
            result[name] = (state or {}).get("emotion", "none").lower()
            result[name + "_frames"] = len(jpegs)
        clips.append(result)
        print(f"face {len(clips)}/{len(rows)}: live={result['live']} "
              f"upload={result['upload']}", flush=True)

    if not clips:
        return {"clips": 0}
    agree = sum(c["live"] == c["upload"] for c in clips)
    live_ok = sum(c["live"] in c["gold"] for c in clips)
    upload_ok = sum(c["upload"] in c["gold"] for c in clips)
    return {
        "clips": len(clips),
        "live_fps": live_fps,
        "upload_fps": upload_fps,
        "label_agreement": agree / len(clips),
        "live_accuracy": live_ok / len(clips),
        "upload_accuracy": upload_ok / len(clips),
        "live_median_seconds": float(np.median(live_s)),
        "upload_median_seconds": float(np.median(upload_s)),
        "live_ms_per_frame": 1000 * sum(live_s) / max(1, sum(c["live_frames"] for c in clips)),
        "upload_ms_per_frame": 1000 * sum(upload_s) / max(1, sum(c["upload_frames"] for c in clips)),
        "disagreements": [c for c in clips if c["live"] != c["upload"]],
    }


def _speech(rows, root: Path, seconds: float) -> np.ndarray:
    """Real validation speech joined end to end until it reaches `seconds`."""
    import soundfile as sf
    pieces, total = [], 0
    for row in rows:
        path = root / row["audio"]["path"]
        if not path.is_file():
            continue
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != 16000:
            continue
        pieces.append(audio.mean(axis=1))
        total += len(pieces[-1])
        if total >= seconds * 16000:
            break
    if not pieces:
        raise RuntimeError("No 16 kHz validation audio found")
    joined = np.concatenate(pieces)
    while len(joined) < seconds * 16000:
        joined = np.concatenate([joined, joined])
    return joined[: int(seconds * 16000)]


def _time(fn, repeats: int = 3) -> float:
    fn()  # warm-up, not counted
    runs = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - started)
    return float(np.median(runs))


def measure_ser(rows, root: Path, lengths) -> dict:
    import torch
    from src.core.config import SER_MAX_SECONDS
    from src.ser.ser_engine import SEREngine, clip_to_tail

    engine = SEREngine()
    out = {"ser_max_seconds": SER_MAX_SECONDS, "lengths": {}}
    for seconds in lengths:
        audio = _speech(rows, root, seconds)
        tail = clip_to_tail(audio, 16000, SER_MAX_SECONDS)
        with _quiet():
            full_t = _time(lambda: engine.predict_waveform(torch.from_numpy(audio), 16000))
            tail_t = _time(lambda: engine.predict_waveform(torch.from_numpy(tail), 16000))
        out["lengths"][str(seconds)] = {"whole_clip_seconds": full_t,
                                         "tail_seconds": tail_t}
        print(f"ser {seconds}s: whole={full_t:.2f}s tail={tail_t:.2f}s", flush=True)
    return out


def measure_asr(rows, root: Path, lengths) -> dict:
    from src.core.config import ASR_LANGUAGE, ASR_BEAM_SIZE, LIVE_ASR_MODEL, UPLOAD_ASR_MODEL
    from src.core.model_registry import registry

    with _quiet():
        live = registry.get("faster_whisper")
        upload = registry.get("whisper")

    def run_live(audio):
        segments, _ = live.transcribe(audio, language=ASR_LANGUAGE, beam_size=ASR_BEAM_SIZE,
                                      temperature=0.0, condition_on_previous_text=False,
                                      vad_filter=True)
        return " ".join(s.text for s in segments)

    def run_upload(audio):
        return upload.transcribe(audio, language=ASR_LANGUAGE, beam_size=ASR_BEAM_SIZE,
                                 temperature=0.0, condition_on_previous_text=False,
                                 fp16=False)["text"]

    out = {"live_model": f"faster-whisper {LIVE_ASR_MODEL} int8",
           "upload_model": f"openai-whisper {UPLOAD_ASR_MODEL} float32", "lengths": {}}
    for seconds in lengths:
        audio = _speech(rows, root, seconds)
        with _quiet():
            live_t = _time(lambda: run_live(audio), repeats=2)
            upload_t = _time(lambda: run_upload(audio), repeats=2)
        out["lengths"][str(seconds)] = {"live_seconds": live_t, "upload_seconds": upload_t}
        print(f"asr {seconds}s: live={live_t:.2f}s upload={upload_t:.2f}s", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "crema_pilot")
    parser.add_argument("--limit", type=int, default=60, help="validation clips for the face check")
    parser.add_argument("--asr", action="store_true", help="also time both ASR models")
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "docs" / "evaluation" / "live_upload_drift.json")
    args = parser.parse_args()

    from src.core.config import LIVE_VIDEO_FPS, UPLOAD_VIDEO_FPS
    from src.core.model_registry import registry

    # SpeechBrain and both ASR models come from the registry, which the server
    # fills at startup. A standalone script has to load them itself.
    with _quiet():
        registry.load_all()

    manifest = json.loads((args.root / "manifest.json").read_text())
    rows = [r for r in manifest["rows"] if r["split"] == "validation"]
    # Spread across actors and emotions instead of taking the first N files.
    rows = sorted(rows, key=lambda r: (r["id"][::-1]))[: args.limit]

    report = {
        "dataset": "CREMA-D validation actors (locked test actors not used)",
        "root": str(args.root),
        "cpu_count": os.cpu_count(),
        "face": measure_face(rows, args.root, LIVE_VIDEO_FPS, UPLOAD_VIDEO_FPS),
        "ser": measure_ser(rows, args.root, [3, 6, 10, 20, 30]),
    }
    if args.asr:
        report["asr"] = measure_asr(rows, args.root, [3, 10, 20])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    summary = {k: v for k, v in report["face"].items() if k != "disagreements"}
    print(json.dumps({"face": summary, "ser": report["ser"],
                      "asr": report.get("asr")}, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
