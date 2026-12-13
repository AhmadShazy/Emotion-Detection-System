"""The promoted face head and learned voice+face fusion, as served."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import crema_heads
from src.streaming.emotion_state_manager import EmotionStateManager

FINAL_TEST = ROOT / "docs" / "evaluation" / "crema_final_test.json"
TEST_FEATURES = ROOT / "data" / "crema_final_test" / "features"
FROZEN = ROOT / "data" / "crema_final_candidate" / "frozen.json"


def _frames(names, value=0.1, count=3):
    return [{name: value + 0.01 * i for name in names} for i in range(count)]


def test_heads_file_matches_the_frozen_candidate():
    heads = crema_heads._load()
    assert heads["labels"] == ["angry", "disgust", "fear", "happy", "neutral", "sad"]
    assert heads["served"] == {"face": True, "av_fusion": True, "voice_label": False}
    assert heads["provenance"]["frozen_sha256"] == (
        "f613f8fdc99e327c7fa12bd507ffbd4ee124cbe13e00048c70837a1632d243d9")
    if FROZEN.exists():
        assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == heads["provenance"]["frozen_sha256"]
        frozen = json.loads(FROZEN.read_text())
        for name in ("voice", "face", "fusion"):
            np.testing.assert_array_equal(heads["heads"][name]["coefficients"],
                                          frozen["heads"][name]["coefficients"])
        assert heads["sad_offsets"] == frozen["sad_offsets"]


def test_face_features_are_mean_then_population_std_in_name_order():
    names = crema_heads._load()["face_feature_names"]
    frames = [{name: float(i) for i, name in enumerate(names)},
              {name: float(i) + 2.0 for i, name in enumerate(names)}]
    features = crema_heads.face_features(frames)
    assert features.shape == (104,)
    np.testing.assert_allclose(features[:52], np.arange(52) + 1.0)
    np.testing.assert_allclose(features[52:], np.ones(52))


def test_face_head_rejects_missing_blendshapes():
    with pytest.raises(ValueError):
        crema_heads.predict_face([{"jawOpen": 0.2}])


def test_readings_are_distributions_over_six_labels():
    names = crema_heads._load()["face_feature_names"]
    face = crema_heads.predict_face(_frames(names))
    voice = crema_heads.predict_voice(np.zeros(768))
    av = crema_heads.predict_av(voice["raw_probabilities"], face["raw_probabilities"], 0.9)
    for reading in (face, voice, av):
        assert set(reading["probabilities"]) == set(crema_heads.labels())
        assert sum(reading["probabilities"].values()) == pytest.approx(1.0)
        assert reading["confidence"] == max(reading["probabilities"].values())


@pytest.mark.skipif(not TEST_FEATURES.exists() or not FINAL_TEST.exists(),
                    reason="Locked-test features exist only on the machine that scored them")
def test_served_heads_reproduce_the_locked_test_predictions():
    """The runtime code must make the decisions the frozen candidate was scored with."""
    report = json.loads(FINAL_TEST.read_text())
    checked = {"face": 0, "fusion": 0}
    for row in report["predictions"]:
        with np.load(TEST_FEATURES / (row["id"] + ".npz"), allow_pickle=False) as record:
            face_vector, voice_vector = record["face"], record["voice"]
            metadata = json.loads(str(record["metadata"]))
        if metadata["face_state"] is None:
            continue
        face = crema_heads._result(crema_heads._predict("face", face_vector),
                                   crema_heads._load()["sad_offsets"]["face"])
        voice = crema_heads.predict_voice(voice_vector)
        av = crema_heads.predict_av(voice["raw_probabilities"], face["raw_probabilities"],
                                    metadata["face_state"]["reliability"])
        assert face["emotion"] == row["predicted"]["face_candidate"], row["id"]
        assert av["emotion"] == row["predicted"]["fusion_candidate"], row["id"]
        checked["face"] += 1
        checked["fusion"] += 1
    assert checked["face"] > 1000


def _voice(emotion="Neutral", raw=None):
    state = {"source": "voice", "emotion": emotion, "confidence": 0.7, "reliability": 0.85}
    if raw is not None:
        state["head_raw_probabilities"] = raw
    return state


def _face(emotion="Sad", raw=None):
    state = {"source": "face", "emotion": emotion, "confidence": 0.6,
             "reliability": 0.9, "instability": 0.1}
    if raw is not None:
        state["head_raw_probabilities"] = raw
    return state


SAD_HEAVY = [0.02, 0.02, 0.02, 0.02, 0.02, 0.90]


def test_fusion_uses_learned_av_when_both_heads_ran():
    result = EmotionStateManager().fuse(None, _voice(raw=SAD_HEAVY), _face(raw=SAD_HEAVY))
    assert result["av_fusion"] == "learned"
    assert result["dominant_emotion"] == "sad"
    # The disagreement between the two separate labels is still reported.
    assert result["conflict_analysis"]["type"] == "internal_sadness"
    assert result["modality_contributions"]["voice"] > 0
    assert result["modality_contributions"]["face"] > 0


VOICE_CALM_SAD = [0.05, 0.05, 0.10, 0.05, 0.45, 0.30]
FACE_SAD = [0.05, 0.10, 0.10, 0.05, 0.25, 0.45]


def test_partial_face_coverage_does_not_push_the_av_head_to_neutral():
    """The AV head saw full coverage in 982 of 984 training clips. Fed 0.9 it
    extrapolates and turns a sad reading into neutral, so serving holds the head
    input at the trained value and uses coverage only as the face's weight."""
    assert crema_heads.predict_av(VOICE_CALM_SAD, FACE_SAD, 1.0)["emotion"] == "sad"
    assert crema_heads.predict_av(VOICE_CALM_SAD, FACE_SAD, 0.9)["emotion"] == "neutral"
    for coverage in (1.0, 0.9, 0.75, 0.5):
        face = _face(raw=FACE_SAD)
        face["reliability"] = coverage
        result = EmotionStateManager().fuse(None, _voice(raw=VOICE_CALM_SAD), face)
        assert result["av_fusion"] == "learned"
        assert result["dominant_emotion"] == "sad", coverage
    full, partial = (EmotionStateManager().fuse(None, _voice(raw=VOICE_CALM_SAD),
                                                dict(_face(raw=FACE_SAD), reliability=r))
                     for r in (1.0, 0.5))
    assert partial["reliability"]["face"] < full["reliability"]["face"]


def test_fusion_falls_back_to_rules_without_head_scores_or_when_disabled(monkeypatch):
    assert EmotionStateManager().fuse(None, _voice(), _face())["av_fusion"] == "rules"
    assert EmotionStateManager().fuse(None, _voice(raw=SAD_HEAVY), None)["av_fusion"] == "rules"
    monkeypatch.setattr(crema_heads, "enabled", lambda: False)
    assert EmotionStateManager().fuse(None, _voice(raw=SAD_HEAVY),
                                      _face(raw=SAD_HEAVY))["av_fusion"] == "rules"


def test_voice_only_label_is_unchanged_by_the_voice_head():
    from src.streaming.unified_pipeline import build_voice_state
    state = build_voice_state("Happy", 0.8, np.zeros(768))
    assert state["emotion"] == "Happy"
    assert len(state["head_raw_probabilities"]) == 6
    assert EmotionStateManager().fuse(None, state, None)["dominant_emotion"] == "happy"


def test_face_state_takes_the_head_label_and_keeps_rule_reading():
    from src.faceexpression.mediapipe_analyzer import _apply_learned_head
    names = crema_heads._load()["face_feature_names"]
    rule_state = {"source": "face", "emotion": "Neutral", "confidence": 1.0,
                  "reliability": 1.0, "instability": 0.0}
    learned = _apply_learned_head(rule_state, _frames(names))
    assert learned["model"] == "crema_face_head_v1"
    assert learned["rule_emotion"] == "Neutral"
    assert learned["emotion"].lower() in crema_heads.labels()
    assert learned["emotion"] != "Surprised"
    assert rule_state["emotion"] == "Neutral"  # input not mutated


def test_face_state_keeps_rules_when_disabled(monkeypatch):
    from src.faceexpression.mediapipe_analyzer import _apply_learned_head
    monkeypatch.setattr(crema_heads, "enabled", lambda: False)
    rule_state = {"source": "face", "emotion": "Happy", "confidence": 1.0,
                  "reliability": 1.0, "instability": 0.0}
    assert _apply_learned_head(rule_state, _frames(crema_heads._load()["face_feature_names"])) is rule_state


@pytest.mark.skipif(not (ROOT / "external" / "speechbrain" / "model.ckpt").exists(),
                    reason="SpeechBrain weights not downloaded")
def test_unrolled_ser_matches_classify_batch_on_real_audio():
    import torch
    from src.ser.ser_engine import SEREngine
    from training.features import load_speech
    classifier = load_speech("cpu")
    classifier.eval()
    engine = SEREngine.__new__(SEREngine)
    engine.classifier = classifier
    rate = 16000
    t = np.arange(2 * rate) / rate
    signal = torch.from_numpy((0.1 * np.sin(2 * np.pi * 180 * t) * np.sin(2 * np.pi * 3 * t)).astype(np.float32))
    label, confidence = engine.predict_waveform(signal, rate)
    with torch.inference_mode():
        _, score, _, text = classifier.classify_batch(signal.unsqueeze(0))
    mapping = {"hap": "Happy", "ang": "Angry", "neu": "Neutral", "sad": "Sad"}
    assert label == mapping[text[0]]
    assert confidence == pytest.approx(float(score[0]), abs=1e-6)
    assert engine.last_embedding.shape == (768,)
