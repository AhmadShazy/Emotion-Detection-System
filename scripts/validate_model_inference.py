"""Check real cached models and local recordings without claiming accuracy.

No HTTP endpoints or LLM forwarding are called. Reports exclude transcripts.
Emotion accuracy and word error rate require human reference annotations.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=ROOT / "data" / "recordings")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asr-limit", type=int, default=3)
    args = parser.parse_args()
    if args.asr_limit < 0:
        parser.error("asr-limit cannot be negative")

    import numpy as np
    import soundfile as sf
    import torch
    from src.core.console import enable_utf8_console
    from src.core.config import ASR_BEAM_SIZE
    from src.core.model_registry import registry
    from src.ser.ser_engine import SEREngine
    from src.faceexpression.mediapipe_analyzer import lease_landmarker, analyze_jpeg_frames
    from src.interactive_modes import process_voice_pipeline
    from src.streaming.call_session import analyze_turn

    enable_utf8_console()
    torch.set_num_threads(4)
    registry.load_all()
    names = ("roberta", "whisper", "faster_whisper", "speechbrain")
    missing = [name for name in names if not registry.is_available(name)]
    if missing:
        raise RuntimeError(f"Missing models: {missing}")
    with lease_landmarker():
        pass
    from PIL import Image
    image_bytes = io.BytesIO()
    Image.new("RGB", (256, 256), "black").save(image_bytes, format="JPEG")
    assert analyze_jpeg_frames([image_bytes.getvalue()]) is None

    files = sorted(args.recordings.glob("*.wav"))
    if not files:
        raise RuntimeError("No local WAV recordings to check")
    engine = SEREngine()
    results = []
    for index, path in enumerate(files):
        audio, rate = sf.read(path, dtype="float32")
        record = {"file": path.name, "sample_rate": rate,
                  "duration_seconds": round(len(audio) / rate, 3)}
        # Existing pipeline logs may contain speech; do not print or persist it.
        with contextlib.redirect_stdout(io.StringIO()):
            started = time.perf_counter()
            label, confidence = engine.predict_emotion(str(path))
            record["ser_seconds"] = round(time.perf_counter() - started, 3)
            assert label in {"Happy", "Sad", "Angry", "Neutral"}
            assert np.isfinite(confidence) and 0 <= confidence <= 1
            record["ser_valid"] = True
            if index < args.asr_limit:
                started = time.perf_counter()
                text_state, voice_state, transcript, _ = process_voice_pipeline(str(path))
                record["upload_seconds"] = round(time.perf_counter() - started, 3)
                record["upload_transcript_words"] = len(transcript.split()) if transcript != "N/A" else 0
                record["upload_text_available"] = text_state is not None
                record["upload_voice_available"] = voice_state is not None

                mono = audio.mean(axis=1) if audio.ndim == 2 else audio
                waveform = torch.from_numpy(mono)
                if rate != 16000:
                    import torchaudio
                    waveform = torchaudio.functional.resample(waveform, rate, 16000)
                started = time.perf_counter()
                payload = analyze_turn(waveform.numpy(), [], f"validation-{index}")
                record["live_seconds"] = round(time.perf_counter() - started, 3)
                record["live_transcript_words"] = len(payload["user_input"]["text"].split())
                scores = payload["emotion_analysis"]["emotion_probabilities"]
                assert abs(sum(scores.values()) - 1) < 0.02
                assert 0 <= payload["emotion_analysis"]["confidence"] <= 1
                record["live_payload_valid"] = True
        results.append(record)
        print(f"Validated recording {index + 1}/{len(files)}", flush=True)

    report = {
        "purpose": "Inference smoke test; no ground truth, no accuracy or WER claim",
        "models_loaded": list(names) + ["mediapipe"],
        "blank_frame_returns_no_face": True,
        "asr_settings": {"language": "en", "beam_size": ASR_BEAM_SIZE},
        "torch_threads": 4,
        "recordings": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}; these checks measure operation, not accuracy.")


if __name__ == "__main__":
    main()
