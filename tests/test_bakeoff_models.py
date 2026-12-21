"""The experimental bake-off models: off by default, correct wiring when on."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import bakeoff_models, config, crema_heads
from src.core.model_registry import registry
from src.streaming.emotion_state_manager import EmotionStateManager


@pytest.fixture
def new_models(monkeypatch):
    monkeypatch.setattr(config, "FACE_MODEL", "emotieff")
    monkeypatch.setattr(config, "VOICE_MODEL", "sb_e2v")
    monkeypatch.setattr(config, "LIVE_ASR_ENGINE", "sensevoice")


def _frames(eff=0.0, count=3):
    names = crema_heads._load()["face_feature_names"]
    return [{**{n: 0.1 for n in names},
             bakeoff_models.EFF_KEY: np.full(1280, eff, np.float32)} for _ in range(count)]


def test_everything_is_off_by_default():
    assert (config.FACE_MODEL, config.VOICE_MODEL, config.LIVE_ASR_ENGINE) == (
        "blendshape", "speechbrain", "whisper")
    assert registry._experimental_loaders() == []
    assert set(registry.status()["models"]) == {"roberta", "whisper", "faster_whisper", "speechbrain"}


def test_switches_add_the_three_loaders(new_models):
    assert [name for name, _ in registry._experimental_loaders()] == [
        "emotieff", "emotion2vec", "sensevoice"]


def test_default_reading_ignores_extra_frame_features():
    frames = _frames(eff=5.0)
    plain = [{k: v for k, v in f.items() if k != bakeoff_models.EFF_KEY} for f in frames]
    assert crema_heads.predict_face(frames) == crema_heads.predict_face(plain)


def test_new_heads_give_the_same_six_labels(new_models):
    face = crema_heads.predict_face(_frames())
    voice = crema_heads.predict_voice(np.zeros(1536))
    av = crema_heads.predict_av(voice["raw_probabilities"], face["raw_probabilities"], 1.0)
    for reading in (face, voice, av):
        assert list(reading["probabilities"]) == ["angry", "disgust", "fear", "happy", "neutral", "sad"]
        assert sum(reading["probabilities"].values()) == pytest.approx(1.0)


def test_new_face_head_needs_its_image_features(new_models):
    with pytest.raises(ValueError):
        crema_heads.predict_face([{k: v for k, v in f.items() if k != bakeoff_models.EFF_KEY}
                                  for f in _frames()])


@pytest.mark.parametrize("face, voice", [("emotieff", "speechbrain"), ("blendshape", "sb_e2v")])
def test_one_new_and_one_old_model_uses_rule_fusion(monkeypatch, face, voice):
    monkeypatch.setattr(config, "FACE_MODEL", face)
    monkeypatch.setattr(config, "VOICE_MODEL", voice)
    raw = [0.02, 0.02, 0.02, 0.02, 0.02, 0.90]
    base = {"confidence": 0.7, "reliability": 1.0, "emotion": "Sad", "head_raw_probabilities": raw}
    assert EmotionStateManager().fuse(None, dict(base), dict(base))["av_fusion"] == "rules"


def _engine():
    import torch
    from src.ser.ser_engine import SEREngine
    codes = ["neu", "ang", "hap", "sad"]
    engine = SEREngine.__new__(SEREngine)
    engine.classifier = types.SimpleNamespace(
        encode_batch=lambda s: torch.zeros(1, 1, 768),
        mods=types.SimpleNamespace(output_mlp=lambda e: torch.tensor([[[0.1, 0.2, 0.6, 0.1]]])),
        hparams=types.SimpleNamespace(
            softmax=lambda x: x,
            label_encoder=types.SimpleNamespace(
                decode_torch=lambda i: [codes[int(k)] for k in i.flatten()])))
    return engine


def test_voice_engine_uses_the_combined_head(new_models, monkeypatch):
    import torch
    fake = types.SimpleNamespace(generate=lambda *a, **k: [{"feats": np.zeros(768)}])
    monkeypatch.setitem(registry._models, "emotion2vec", fake)
    engine = _engine()
    label, confidence = engine.predict_waveform(torch.zeros(16000), 16000)
    assert engine.last_embedding.shape == (1536,)
    assert set(engine.last_probabilities) == {"Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"}
    assert engine.last_probabilities[label] == confidence


def test_voice_engine_keeps_speechbrain_when_emotion2vec_fails(new_models, monkeypatch):
    import torch
    monkeypatch.delitem(registry._models, "emotion2vec", raising=False)
    engine = _engine()
    label, _ = engine.predict_waveform(torch.zeros(16000), 16000)
    assert label == "Happy"
    assert engine.last_embedding is None


def test_sensevoice_tags_are_removed():
    assert bakeoff_models.clean_sensevoice("<|en|><|HAPPY|><|Speech|><|withitn|>It's here!") == "It's here!"
