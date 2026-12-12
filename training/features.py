"""Cache real model features and current predictions without touching the API."""
import argparse
import contextlib
import io
import json
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from training.crema import digest, download, save_json

SPEECH_REVISION = "117a9c3dff08be81a3628eecf6a66b547ec1659b"
FACE_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def load_speech(device):
    from src.core.speechbrain_compat import apply_patches, fetch_kwargs
    apply_patches()
    from speechbrain.inference.interfaces import foreign_class
    from speechbrain.utils.fetching import FetchConfig
    return foreign_class(
        source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
        fetch_config=FetchConfig(revision=SPEECH_REVISION), pymodule_file="custom_interface.py",
        classname="CustomEncoderWav2vec2Classifier", savedir="external/speechbrain",
        run_opts={"device": device}, **fetch_kwargs())


def face_features(path, landmarker):
    import mediapipe as mp
    from PIL import Image
    from src.faceexpression.mediapipe_analyzer import classify_frame, _smooth
    values, emotions, names = [], [], None
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-t", "30",
                        "-vf", "fps=5", str(Path(directory) / "%05d.jpg")],
                       check=True, capture_output=True, timeout=120)
        paths = sorted(Path(directory).glob("*.jpg"))
        if not paths:
            raise ValueError(f"No video frames decoded: {path}")
        for frame in paths:
            with Image.open(frame) as im:
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.array(im.convert("RGB")))
            result = landmarker.detect(image)
            if not result.face_blendshapes:
                continue
            scores = {x.category_name: x.score for x in result.face_blendshapes[0]}
            names = sorted(scores)
            values.append([scores[name] for name in names])
            emotions.append(classify_frame(scores))
    if not values:
        return np.zeros(104, dtype=np.float32), None, None
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.shape[1] != 52:
        raise ValueError("Expected 52 MediaPipe blendshapes")
    smoothed = _smooth(emotions, window=10)
    dominant, count = Counter(smoothed).most_common(1)[0]
    state = {"source": "face", "emotion": dominant,
             "confidence": count / len(smoothed), "reliability": len(values) / len(paths),
             "instability": sum(a != b for a, b in zip(emotions, emotions[1:])) / len(emotions)}
    return np.concatenate([matrix.mean(0), matrix.std(0)]), state, names


def extract(root, device="cpu", limit=0):
    import torch
    import torchaudio
    import soundfile as sf
    from src.faceexpression.mediapipe_analyzer import MODEL_PATH, lease_landmarker
    from src.streaming.emotion_state_manager import EmotionStateManager
    from src.streaming.unified_pipeline import build_voice_state
    torch.set_num_threads(4)
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU requested but unavailable. Select a free T4 runtime or explicitly choose CPU.")
    download(FACE_URL, Path(MODEL_PATH))
    classifier = load_speech(device)
    classifier.eval()
    signature = {"manifest_sha256": digest(root / "manifest.json"),
        "speech_revision": SPEECH_REVISION, "face_model_sha256": digest(MODEL_PATH),
        "speech_weights_sha256": {name: digest(Path("external/speechbrain") / name)
                                  for name in ["wav2vec2.ckpt", "model.ckpt", "label_encoder.ckpt"]},
        "extractor_sha256": digest(__file__),
        "face_rules_sha256": digest("src/faceexpression/mediapipe_analyzer.py"),
        "fusion_rules_sha256": digest("src/streaming/emotion_state_manager.py"),
        "voice_builder_sha256": digest("src/streaming/unified_pipeline.py"),
        "feature_format": "voice_mean768_face_mean_std104_fps5", "device": device}
    cache = root / "features"
    cache.mkdir(exist_ok=True)
    signature_path = cache / "signature.json"
    if signature_path.exists() and json.loads(signature_path.read_text()) != signature:
        raise ValueError("Feature cache does not match this experiment; use a new data directory")
    save_json(signature_path, signature)
    rows = [row for row in manifest["rows"] if row["split"] != "test"]
    if limit:
        rows = rows[:limit]
    names = None
    mapping = {"ang": "angry", "hap": "happy", "neu": "neutral", "sad": "sad"}
    with lease_landmarker() as landmarker, torch.inference_mode():
        for i, row in enumerate(rows, 1):
            target = cache / (row["id"] + ".npz")
            if target.exists():
                continue
            started = time.perf_counter()
            audio, rate = sf.read(root / row["audio"]["path"], always_2d=True, dtype="float32")
            signal = torch.from_numpy(audio.mean(axis=1)).unsqueeze(0)
            if rate != 16000:
                signal = torchaudio.functional.resample(signal, rate, 16000)
            if not torch.isfinite(signal).all() or signal.numel() == 0:
                raise ValueError(f'Invalid audio: {row["id"]}')
            embedding = classifier.encode_batch(signal)
            probabilities = classifier.hparams.softmax(classifier.mods.output_mlp(embedding)).flatten()
            indices = torch.arange(len(probabilities), device=probabilities.device)
            codes = classifier.hparams.label_encoder.decode_torch(indices)
            voice_scores = {mapping[code]: float(score) for code, score in zip(codes, probabilities)}
            voice_label = max(voice_scores, key=voice_scores.get)
            voice_state = build_voice_state(voice_label, voice_scores[voice_label])
            voice_seconds = time.perf_counter() - started
            face, face_state, feature_names = face_features(root / row["video"]["path"], landmarker)
            if feature_names:
                if names is not None and names != feature_names:
                    raise ValueError("Blendshape feature order changed")
                names = feature_names
                save_json(cache / "face_feature_names.json", names)
            with contextlib.redirect_stdout(io.StringIO()):
                fusion = EmotionStateManager().fuse(None, voice_state, face_state)
            metadata = {"id": row["id"], "voice_state": voice_state, "voice_scores": voice_scores,
                        "face_state": face_state, "fusion_prediction": fusion["dominant_emotion"],
                        "voice_seconds": voice_seconds, "total_seconds": time.perf_counter() - started}
            # Atomic write: a disconnected runtime cannot leave a valid-looking partial cache.
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, voice=embedding.flatten().cpu().numpy(), face=face,
                                    metadata=np.array(json.dumps(metadata)))
            temporary.replace(target)
            if i % 20 == 0 or i == len(rows):
                print(f"Features {i}/{len(rows)}: {row['id']}", flush=True)
    print(f"Features complete: {len(rows)} requested clips; test split excluded.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/crema_pilot"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Smoke check only; trainer refuses incomplete caches")
    options = parser.parse_args()
    extract(options.root, options.device, options.limit)
