"""
src/core/crema_heads.py
=======================
The small trained classifiers promoted after the CREMA-D locked test
(docs/FINAL_TEST_RESULTS.md). They sit on top of the feature extractors the
app already runs; neither extractor changes:

  * face  - reads the 52 MediaPipe blendshapes per frame. The head sees the
            mean and standard deviation of each blendshape over the frames that
            contain a face (104 numbers) and returns six emotion scores.
  * voice - reads the 768-value SpeechBrain wav2vec2 embedding. Served ONLY as
            an input to AV fusion. The standalone voice label stays on the
            SpeechBrain IEMOCAP output, because the voice head failed the
            sadness check on the locked test.
  * AV fusion - combines the voice and face head scores, face coverage and a
            face-found flag into one voice+face reading.

Pure numpy, read from a JSON file of arrays: no pickle, no training code.
Set USE_LEARNED_HEADS=false to fall back to the earlier face rules and
rule-based fusion without a code change.
"""

import json
import os
from functools import lru_cache

import numpy as np

from src.core import bakeoff_models
from src.core.config import USE_LEARNED_HEADS

HEADS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "crema_heads_v1.json")
FORMAT = "crema_heads_v1"

# Face coverage seen by the AV fusion head in training: 982 of its 984 clips had
# a face in every sampled frame. Serving passes this value instead of the live
# coverage so the head does not extrapolate (see EmotionStateManager._learned_av).
TRAINED_FACE_COVERAGE = 1.0


class HeadsUnavailable(RuntimeError):
    """The heads file is missing or malformed; callers fall back to the rules."""


@lru_cache(maxsize=1)
def _load(path: str = HEADS_PATH) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            heads = json.load(handle)
    except (OSError, ValueError) as exc:
        raise HeadsUnavailable(f"Cannot read {path}: {exc}") from exc
    if heads.get("format") != FORMAT:
        raise HeadsUnavailable(f"Unexpected heads format: {heads.get('format')!r}")
    labels = heads["labels"]
    expected_inputs = {"voice": 768, "face": 104, "fusion": 2 * len(labels) + 2}
    for name, size in expected_inputs.items():
        head = heads["heads"][name]
        if head["classes"] != labels or len(head["mean"]) != size:
            raise HeadsUnavailable(f"Head {name!r} does not match its declared inputs")
        for key in ("mean", "scale", "coefficients", "intercept"):
            head[key] = np.asarray(head[key], dtype=np.float64)
    if len(heads["face_feature_names"]) != 52:
        raise HeadsUnavailable("Expected 52 face blendshape names")
    return heads


def enabled() -> bool:
    """True when the learned heads should be used and actually load."""
    if not USE_LEARNED_HEADS:
        return False
    try:
        _load()
        return True
    except HeadsUnavailable as exc:
        print(f"[CremaHeads] Falling back to rules: {exc}")
        return False


def labels() -> list:
    return list(_load()["labels"])


def _predict(name: str, features, heads: dict | None = None) -> np.ndarray:
    head = (heads or _load())["heads"][name]
    x = np.asarray(features, dtype=np.float64).reshape(1, -1)
    if x.shape[1] != head["mean"].shape[0] or not np.isfinite(x).all():
        raise ValueError(f"{name} head expects {head['mean'].shape[0]} finite values")
    logits = ((x - head["mean"]) / head["scale"]) @ head["coefficients"].T + head["intercept"]
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return (probabilities / probabilities.sum(axis=1, keepdims=True))[0]


def _shift_sad(probabilities: np.ndarray, offset: float) -> np.ndarray:
    """The declared sad offset chosen on training actors; 0 leaves scores unchanged."""
    if not offset:
        return probabilities
    logits = np.log(np.clip(probabilities, 1e-12, 1.0))
    logits[labels().index("sad")] += offset
    logits -= logits.max()
    shifted = np.exp(logits)
    return shifted / shifted.sum()


def _result(probabilities: np.ndarray, offset: float) -> dict:
    """Label from the offset scores; reported scores are the offset scores too."""
    shifted = _shift_sad(probabilities, offset)
    names = labels()
    best = int(shifted.argmax())
    return {"emotion": names[best], "confidence": float(shifted[best]),
            "probabilities": {name: float(p) for name, p in zip(names, shifted)},
            "raw_probabilities": [float(p) for p in probabilities]}


def face_features(blendshape_frames: list) -> np.ndarray:
    """Mean then population std of each blendshape, in the trained name order.

    blendshape_frames: one {name: score} dict per frame that contained a face.
    """
    if not blendshape_frames:
        raise ValueError("No frames with a face")
    names = _load()["face_feature_names"]
    missing = set(names) - set(blendshape_frames[0])
    if missing:
        raise ValueError(f"Blendshapes missing from MediaPipe output: {sorted(missing)[:3]}")
    matrix = np.asarray([[frame[name] for name in names] for frame in blendshape_frames],
                        dtype=np.float32)
    return np.concatenate([matrix.mean(axis=0), matrix.std(axis=0)])


def predict_face(blendshape_frames: list) -> dict:
    """Six-class face reading for a clip, from per-frame blendshape scores.

    With FACE_MODEL=emotieff the experimental bake-off head reads them together
    with the EmotiEffLib features the frames carry.
    """
    if bakeoff_models.face_on():
        heads = bakeoff_models.load_heads()
        vector = bakeoff_models.face_vector(blendshape_frames, face_features(blendshape_frames))
        return _result(_predict("face", vector, heads), heads["sad_offsets"]["face"])
    return _result(_predict("face", face_features(blendshape_frames)), _load()["sad_offsets"]["face"])


def predict_voice(embedding) -> dict:
    """Six-class voice-head reading. Used only as an AV fusion input.

    With VOICE_MODEL=sb_e2v the embedding is the 1536-value combined one and the
    experimental bake-off head reads it (then it is also the voice label).
    """
    if bakeoff_models.voice_on():
        heads = bakeoff_models.load_heads()
        return _result(_predict("voice", np.asarray(embedding).reshape(-1), heads),
                       heads["sad_offsets"]["voice"])
    return _result(_predict("voice", np.asarray(embedding).reshape(-1)), _load()["sad_offsets"]["voice"])


def predict_av(voice_raw: list, face_raw: list, coverage: float) -> dict:
    """Learned voice+face fusion from the two heads' unshifted scores.

    Each fusion head was fitted on the scores of its own pair of heads, so a mix
    of one old and one new model has none: that raises, and the caller falls
    back to rule-based fusion.
    """
    if bakeoff_models.face_on() != bakeoff_models.voice_on():
        raise ValueError("No learned fusion for one served and one experimental head")
    heads = bakeoff_models.load_heads() if bakeoff_models.face_on() else _load()
    features = np.concatenate([np.asarray(voice_raw, dtype=np.float64),
                               np.asarray(face_raw, dtype=np.float64),
                               [float(coverage), 1.0]])
    return _result(_predict("fusion", features, heads), heads["sad_offsets"]["fusion"])
