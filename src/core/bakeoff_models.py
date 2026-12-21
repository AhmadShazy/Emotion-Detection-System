"""
src/core/bakeoff_models.py
==========================
EXPERIMENTAL: the bake-off winners (docs/MODEL_BAKEOFF.md), for trying in the
real app next to the served models. Everything here is off by default.

    FACE_MODEL=emotieff      EmotiEffLib B0 face features + blendshapes
    VOICE_MODEL=sb_e2v       SpeechBrain + emotion2vec+ base embeddings
    LIVE_ASR_ENGINE=sensevoice   SenseVoice-Small for live speech-to-text

Not promoted. Neither head passed protocol v2 on the second check group
(sadness), the voice+face head is a research fallback that no setting got
through protocol v2, and emotion2vec+ has probably seen CREMA-D, so its
measured accuracy may be too good.

The heads are plain arrays in models/bakeoff_heads_v1.json, written by
scripts/export_bakeoff_heads.py. The output labels are the same six as the
served heads, so the payload contract does not change.
"""

import json
import os
import re
import threading
from functools import lru_cache

import numpy as np

from src.core import config

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEADS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "bakeoff_heads_v1.json")
FORMAT = "bakeoff_heads_v1"

E2V_DIR = os.path.join(PROJECT_ROOT, "external", "emotion2vec_plus_base")
SENSEVOICE_DIR = os.path.join(PROJECT_ROOT, "external", "sensevoice_small")
EFF_MODEL = "enet_b0_8_best_vgaf"

# Per-frame EmotiEffLib features travel inside the blendshape dict under this
# key, so the smoothing windows and frame lists keep working unchanged.
EFF_KEY = "_emotieff"
FACE_MARGIN = 0.25   # same crop margin as scripts/face_bakeoff.py

# FunASR models keep per-call state on the shared object.
_E2V_LOCK = threading.Lock()
_SENSEVOICE_LOCK = threading.Lock()


def face_on() -> bool:
    return config.FACE_MODEL == "emotieff"


def voice_on() -> bool:
    return config.VOICE_MODEL == "sb_e2v"


def sensevoice_on() -> bool:
    return config.LIVE_ASR_ENGINE == "sensevoice"


@lru_cache(maxsize=1)
def load_heads() -> dict:
    with open(HEADS_PATH, encoding="utf-8") as handle:
        heads = json.load(handle)
    if heads.get("format") != FORMAT:
        raise ValueError(f"Unexpected heads format: {heads.get('format')!r}")
    for name, size in {"voice": 1536, "face": 2664, "fusion": 14}.items():
        head = heads["heads"][name]
        if head["classes"] != heads["labels"] or len(head["mean"]) != size:
            raise ValueError(f"Bake-off head {name!r} does not match its declared inputs")
        for key in ("mean", "scale", "coefficients", "intercept"):
            head[key] = np.asarray(head[key], dtype=np.float64)
    return heads


# ── Loaders, called by ModelRegistry ──────────────────────────────────────────

def _load_funasr(path: str):
    if not os.path.isfile(os.path.join(path, "model.pt")):
        raise RuntimeError(f"Model missing at {path}. Run: python scripts/download_bakeoff_models.py")
    from funasr import AutoModel
    return AutoModel(model=path, disable_update=True, device="cpu", disable_pbar=True)


def load_emotion2vec():
    return _load_funasr(E2V_DIR)


def load_sensevoice():
    return _load_funasr(SENSEVOICE_DIR)


def load_emotieff():
    from emotiefflib.facial_analysis import EmotiEffLibRecognizer
    return EmotiEffLibRecognizer(engine="onnx", model_name=EFF_MODEL)


# ── Face ──────────────────────────────────────────────────────────────────────

def crop_face(image: np.ndarray, landmarks) -> np.ndarray:
    """Square crop around the MediaPipe landmarks, exactly as in the bake-off."""
    h, w = image.shape[:2]
    xs = np.array([p.x for p in landmarks]) * w
    ys = np.array([p.y for p in landmarks]) * h
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * FACE_MARGIN)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return image[y0:y1, x0:x1]


def frame_features(rgb: np.ndarray, landmarks) -> np.ndarray | None:
    """1280 EmotiEffLib features for one frame, or None if the crop is empty."""
    crop = crop_face(rgb, landmarks)
    if not crop.size:
        return None
    from src.core.model_registry import registry
    features = registry.get("emotieff").extract_features([np.ascontiguousarray(crop)])
    return np.asarray(features, dtype=np.float32).reshape(-1)


def face_vector(blendshape_frames: list, blendshape_stats: np.ndarray) -> np.ndarray:
    """EmotiEffLib mean+std over the frames that have it, then blendshape mean+std."""
    eff = [frame[EFF_KEY] for frame in blendshape_frames if frame.get(EFF_KEY) is not None]
    if not eff:
        raise ValueError("No EmotiEffLib features for this clip")
    matrix = np.stack(eff)
    return np.concatenate([matrix.mean(axis=0), matrix.std(axis=0), blendshape_stats])


# ── Voice ─────────────────────────────────────────────────────────────────────

def voice_vector(speechbrain_embedding: np.ndarray, signal_16k: np.ndarray) -> np.ndarray:
    """SpeechBrain embedding followed by the emotion2vec+ utterance embedding."""
    from src.core.model_registry import registry
    model = registry.get("emotion2vec")
    with _E2V_LOCK:
        result = model.generate(np.asarray(signal_16k, dtype=np.float32).reshape(-1), fs=16000,
                                granularity="utterance", extract_embedding=True)[0]
    e2v = np.asarray(result["feats"], dtype=np.float32).reshape(-1)
    return np.concatenate([np.asarray(speechbrain_embedding, dtype=np.float32).reshape(-1), e2v])


# ── Speech to text ────────────────────────────────────────────────────────────

def clean_sensevoice(raw: str) -> str:
    """Drops the <|en|><|HAPPY|><|Speech|> style tags and keeps the words."""
    return re.sub(r"<\|[^|]*\|>", "", raw).strip()


def transcribe_sensevoice(audio_16k: np.ndarray) -> str:
    # use_itn=True adds punctuation, which the text reliability rule reads
    # ("!" and "?"). The bake-off used False because it scored bare words.
    from src.core.model_registry import registry
    model = registry.get("sensevoice")
    with _SENSEVOICE_LOCK:
        result = model.generate(np.asarray(audio_16k, dtype=np.float32).reshape(-1), fs=16000,
                                language=config.ASR_LANGUAGE, use_itn=True)
    return clean_sensevoice(result[0]["text"]) if result else ""
