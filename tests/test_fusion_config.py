"""
tests/test_fusion_config.py
===========================
The fusion numbers live in src/core/config.py (FYP 2 Phase 3, flaw #11).

Before this, the modality weights (0.4/0.3/0.3), the trust values
(0.9/0.8/1.0), the conflict factors (x1.5 / x0.5) and the text reliability
rule (0.7 under 3 words, +0.2 for "!" or "?") were written straight into the
fusion code. These tests pin down that:
- the defaults are exactly the old values, so the payload cannot change;
- fusion and build_text_state really read the settings;
- a bad environment value falls back to the default instead of breaking fusion;
- only the RATIOS of the weights matter;
- setting both voice and face weights to 0 does not crash fusion.

No models, no server, milliseconds.
"""

import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.core import config
from src.streaming.emotion_state_manager import EmotionStateManager
from src.streaming.unified_pipeline import build_text_state


def _text(emotion="sadness", score=0.8):
    return {"emotion": emotion, "confidence": score, "reliability": 1.0,
            "probabilities": {emotion: score}}


def _voice(emotion="angry", score=0.7):
    rest = (1.0 - score) / 3
    probs = {label: rest for label in ("angry", "happy", "neutral", "sad")}
    probs[emotion] = score
    return {"emotion": emotion, "confidence": score, "reliability": 1.0,
            "probabilities": probs}


def _face(emotion="happy", score=0.8, reliability=1.0):
    return {"emotion": emotion, "confidence": score, "reliability": reliability}


# ── Defaults are the old hard-coded values ────────────────────────────────────

def test_defaults_match_the_old_hard_coded_numbers():
    assert config.FUSION_WEIGHT_VOICE == 0.4
    assert config.FUSION_WEIGHT_FACE == 0.3
    assert config.FUSION_WEIGHT_TEXT == 0.3
    assert config.FUSION_TRUST_VOICE == 0.9
    assert config.FUSION_TRUST_FACE == 0.8
    assert config.FUSION_TRUST_TEXT == 1.0
    assert config.CONFLICT_TRUSTED_FACTOR == 1.5
    assert config.CONFLICT_DOUBTED_FACTOR == 0.5
    assert config.TEXT_SHORT_WORDS == 3
    assert config.TEXT_SHORT_RELIABILITY == 0.7
    assert config.TEXT_PUNCTUATION_BONUS == 0.2


def test_manager_reads_the_settings():
    manager = EmotionStateManager()
    assert manager.base_weights == {"voice": 0.4, "face": 0.3, "text": 0.3}
    assert manager.calibration == {"voice": 0.9, "face": 0.8, "text": 1.0}
    assert manager.conflict_trusted_factor == 1.5
    assert manager.conflict_doubted_factor == 0.5


def test_text_reliability_rule_is_unchanged_by_default():
    result = [{"label": "neutral", "score": 0.6}]
    assert build_text_state("ok fine", result)["reliability"] == 0.7
    assert build_text_state("ok fine?", result)["reliability"] == pytest.approx(0.9)
    assert build_text_state("this is a longer message", result)["reliability"] == 1.0
    assert build_text_state("this is a longer message!", result)["reliability"] == 1.0


# ── The settings are really used ──────────────────────────────────────────────

def test_text_reliability_follows_config(monkeypatch):
    monkeypatch.setattr(config, "TEXT_SHORT_WORDS", 5)
    monkeypatch.setattr(config, "TEXT_SHORT_RELIABILITY", 0.5)
    monkeypatch.setattr(config, "TEXT_PUNCTUATION_BONUS", 0.0)
    result = [{"label": "neutral", "score": 0.6}]
    assert build_text_state("one two three four", result)["reliability"] == 0.5
    assert build_text_state("one two three four?", result)["reliability"] == 0.5
    assert build_text_state("one two three four five", result)["reliability"] == 1.0


def test_weights_change_who_wins(monkeypatch):
    """Text says sad, voice says angry; the heavier side wins."""
    monkeypatch.setattr(config, "USE_LEARNED_HEADS", False)
    monkeypatch.setattr(config, "FUSION_WEIGHT_TEXT", 1.0)
    monkeypatch.setattr(config, "FUSION_WEIGHT_VOICE", 0.1)
    text_heavy = EmotionStateManager().fuse(_text(), _voice(), None)
    assert text_heavy["dominant_family"] == "sad"

    monkeypatch.setattr(config, "FUSION_WEIGHT_TEXT", 0.1)
    monkeypatch.setattr(config, "FUSION_WEIGHT_VOICE", 1.0)
    voice_heavy = EmotionStateManager().fuse(_text(), _voice(), None)
    assert voice_heavy["dominant_family"] == "angry"


def test_only_the_ratios_of_the_weights_matter(monkeypatch):
    first = EmotionStateManager().fuse(_text(), _voice(), _face())
    for name in ("FUSION_WEIGHT_VOICE", "FUSION_WEIGHT_FACE", "FUSION_WEIGHT_TEXT"):
        monkeypatch.setattr(config, name, getattr(config, name) * 10)
    scaled = EmotionStateManager().fuse(_text(), _voice(), _face())
    assert scaled["emotion_probabilities"] == first["emotion_probabilities"]
    assert scaled["confidence"] == first["confidence"]


def test_conflict_factors_of_one_switch_reweighting_off(monkeypatch):
    """Masked anger (happy face, angry voice) on the rule path."""
    from src.core import crema_heads
    monkeypatch.setattr(crema_heads, "enabled", lambda: False)
    face = _face("happy", 0.9)
    voice = _voice("angry", 0.6)
    boosted = EmotionStateManager().fuse(None, voice, face)
    assert boosted["conflict_analysis"]["type"] == "masked_anger"

    monkeypatch.setattr(config, "CONFLICT_TRUSTED_FACTOR", 1.0)
    monkeypatch.setattr(config, "CONFLICT_DOUBTED_FACTOR", 1.0)
    plain = EmotionStateManager().fuse(None, voice, face)
    # Still detected and reported, just not reweighted.
    assert plain["conflict_analysis"]["type"] == "masked_anger"
    assert (plain["emotion_probabilities"]["angry"]
            < boosted["emotion_probabilities"]["angry"])


def test_zero_voice_and_face_weight_does_not_crash(monkeypatch):
    monkeypatch.setattr(config, "FUSION_WEIGHT_VOICE", 0.0)
    monkeypatch.setattr(config, "FUSION_WEIGHT_FACE", 0.0)
    voice = _voice("angry", 0.6)
    voice["head_raw_probabilities"] = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]
    face = _face("angry", 0.6)
    face["head_raw_probabilities"] = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]
    result = EmotionStateManager().fuse(_text(), voice, face)
    # Text is the only modality with weight left, so it decides.
    assert result["dominant_family"] == "sad"


# ── Bad environment values fall back to the default ───────────────────────────

@pytest.mark.parametrize("raw", ["-0.4", "abc", "inf", "nan"])
def test_bad_weight_values_fall_back(monkeypatch, raw):
    monkeypatch.setenv("FUSION_WEIGHT_VOICE", raw)
    assert config._env_weight("FUSION_WEIGHT_VOICE", 0.4) == 0.4


def test_good_weight_value_is_read(monkeypatch):
    monkeypatch.setenv("FUSION_WEIGHT_VOICE", "2.5")
    assert config._env_weight("FUSION_WEIGHT_VOICE", 0.4) == 2.5
