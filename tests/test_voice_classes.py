"""
tests/test_voice_classes.py
===========================
Flaw #7: six voice classes for the voice-only reading, and the words-vs-voice
"possible_sarcasm" conflict. Pure logic; no model is loaded.
"""

import pytest

from src.core import config
from src.core.voice_classes import GRAFT_CAP, blend, combine, graft
from src.streaming.emotion_state_manager import EmotionStateManager

SB = {"Happy": 0.1, "Angry": 0.5, "Neutral": 0.3, "Sad": 0.1}
HEAD = {"angry": 0.2, "disgust": 0.1, "fear": 0.5, "happy": 0.05,
        "neutral": 0.1, "sad": 0.05}


def test_speechbrain_mode_changes_nothing():
    assert combine(SB, HEAD, "speechbrain", 1.0) is None
    assert combine(SB, HEAD, "unknown", 1.0) is None
    assert combine(SB, None, "blend", 0.5) is None


def test_blend_is_a_weighted_average():
    out = blend(SB, HEAD, 0.5)
    assert out["angry"] == pytest.approx(0.35)
    assert out["fear"] == pytest.approx(0.25)
    assert sum(out.values()) == pytest.approx(1.0)
    # w = 1 is SpeechBrain alone, w = 0 the head alone.
    assert blend(SB, HEAD, 1.0)["fear"] == 0.0
    assert blend(SB, HEAD, 0.0)["fear"] == pytest.approx(0.5)


def test_graft_keeps_speechbrains_order_of_its_four_classes():
    out = graft(SB, HEAD, 1.0)
    extra = 0.6  # head fear + disgust
    assert out["fear"] == pytest.approx(extra * 0.5 / 0.6)
    assert out["disgust"] == pytest.approx(extra * 0.1 / 0.6)
    assert out["angry"] == pytest.approx(0.5 * (1 - extra))
    assert out["sad"] / out["happy"] == pytest.approx(1.0)
    assert sum(out.values()) == pytest.approx(1.0)


def test_graft_is_capped():
    out = graft(SB, {"fear": 1.0}, 5.0)
    assert out["fear"] == pytest.approx(GRAFT_CAP)


def test_combine_uses_speechbrain_label_style_and_sums_to_one():
    out = combine(SB, HEAD, "graft", 1.0)
    assert set(out) == {"Happy", "Angry", "Neutral", "Sad", "Fear", "Disgust"}
    assert sum(out.values()) == pytest.approx(1.0)
    assert max(out, key=out.get) == "Fear"


def test_build_voice_state_uses_six_classes_when_configured(monkeypatch):
    from src.core import crema_heads
    from src.streaming import unified_pipeline

    monkeypatch.setattr(crema_heads, "enabled", lambda: True)
    monkeypatch.setattr(crema_heads, "predict_voice", lambda emb: {
        "probabilities": HEAD, "raw_probabilities": list(HEAD.values())})

    monkeypatch.setattr(config, "VOICE_CLASSES", "speechbrain")
    state = unified_pipeline.build_voice_state("Angry", 0.5, embedding=[0.0], probabilities=SB)
    assert state["emotion"] == "Angry" and set(state["probabilities"]) == set(SB)

    monkeypatch.setattr(config, "VOICE_CLASSES", "graft")
    monkeypatch.setattr(config, "VOICE_CLASS_WEIGHT", 1.0)
    state = unified_pipeline.build_voice_state("Angry", 0.5, embedding=[0.0], probabilities=SB)
    assert state["emotion"] == "Fear"
    assert "Disgust" in state["probabilities"]
    assert state["head_raw_probabilities"] == list(HEAD.values())


def _text(probabilities):
    top = max(probabilities, key=probabilities.get)
    return {"emotion": top, "confidence": probabilities[top], "reliability": 1.0,
            "probabilities": probabilities}


ANGRY_VOICE = {"emotion": "Angry", "confidence": 0.8, "reliability": 1.0}
CALM_VOICE = {"emotion": "Neutral", "confidence": 0.8, "reliability": 1.0}
HAPPY_FACE = {"emotion": "happy", "confidence": 0.8, "reliability": 1.0}


def test_positive_words_with_angry_voice_report_possible_sarcasm():
    m = EmotionStateManager()
    flag, kind, details = m.detect_conflict(
        _text({"joy": 0.7, "neutral": 0.2}), ANGRY_VOICE, None)
    assert (flag, kind) == (True, "possible_sarcasm") and details


def test_no_sarcasm_without_angry_voice_or_positive_words():
    m = EmotionStateManager()
    assert m.detect_conflict(_text({"joy": 0.7}), CALM_VOICE, None)[0] is False
    assert m.detect_conflict(_text({"neutral": 0.9}), ANGRY_VOICE, None)[0] is False
    # Happy family under SARCASM_TEXT_SHARE of the mass: not flagged.
    assert m.detect_conflict(_text({"neutral": 0.6, "joy": 0.4}), ANGRY_VOICE, None)[0] is False
    # Text alone can never report a conflict.
    assert m.detect_conflict(_text({"joy": 0.9}), None, None)[0] is False


def test_face_voice_pattern_wins_over_sarcasm():
    m = EmotionStateManager()
    _, kind, _ = m.detect_conflict(_text({"joy": 0.9}), ANGRY_VOICE, HAPPY_FACE)
    assert kind == "masked_anger"


def test_sarcasm_reweights_nothing():
    """Detection only: the fused scores equal those of a fusion without the flag."""
    text = _text({"joy": 0.7, "neutral": 0.2})
    voice = dict(ANGRY_VOICE, probabilities={"Angry": 0.8, "Neutral": 0.2})
    flagged = EmotionStateManager().fuse(text, voice, None)
    assert flagged["conflict_analysis"]["type"] == "possible_sarcasm"
    plain = EmotionStateManager()
    plain.detect_conflict = lambda *a: (False, "none", "")
    assert plain.fuse(text, voice, None)["emotion_probabilities"] == \
        flagged["emotion_probabilities"]
