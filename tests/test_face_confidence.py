"""
tests/test_face_confidence.py
=============================
Flaw #9: face confidence has ONE meaning, the chance the face label is right,
whether the trained head or the fallback rules produced it; and the timeline
comes from the same reader as the label.

No MediaPipe or video needed: these feed per-frame rule labels and blendshape
dicts straight into _read_face, the step both the upload and live paths share.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import crema_heads
from src.faceexpression import mediapipe_analyzer as face


def _frames(count=12, value=0.1):
    names = crema_heads._load()["face_feature_names"]
    return [{name: value + 0.01 * (i % 3) for name in names} for i in range(count)]


# ── Rule reading ──────────────────────────────────────────────────────────────

def test_rule_probabilities_cover_the_five_rule_labels_and_sum_to_one():
    probs = face._rule_probabilities(["Happy"] * 6 + ["Neutral"] * 4)
    assert set(probs) == set(face.RULE_LABELS)
    assert sum(probs.values()) == pytest.approx(1.0)
    assert max(probs, key=probs.get) == "Happy"


def test_unanimous_rule_clip_is_no_longer_full_confidence():
    """All frames agreeing used to read 1.0; the rules are right ~37% of the time."""
    probs = face._rule_probabilities(["Neutral"] * 10)
    expected = face.RULE_CONFIDENCE_SCALE + (1 - face.RULE_CONFIDENCE_SCALE) / 5
    assert probs["Neutral"] == pytest.approx(expected)
    assert probs["Neutral"] == pytest.approx(0.40)


def test_more_frame_agreement_still_means_more_confidence():
    split = face._rule_probabilities(["Angry"] * 5 + ["Neutral"] * 5)["Angry"]
    most = face._rule_probabilities(["Angry"] * 9 + ["Neutral"])["Angry"]
    assert split < most


def test_rules_mode_keeps_the_label_and_reports_its_own_probability(monkeypatch):
    monkeypatch.setattr(crema_heads, "enabled", lambda: False)
    emotions = ["Happy"] * 8 + ["Neutral"] * 2
    labels, state = face._read_face(emotions, _frames(10), 10, 12, fps=5)
    assert state["emotion"] == "Happy"
    assert state["confidence"] == pytest.approx(state["probabilities"]["Happy"])
    assert state["confidence"] < 0.5
    assert state["reliability"] == pytest.approx(10 / 12)
    assert "model" not in state
    assert labels == face._smooth(emotions, window=face._smoothing_window(5))


# ── Head reading ──────────────────────────────────────────────────────────────

def test_head_mode_confidence_is_the_head_probability():
    frames = _frames(10)
    _labels, state = face._read_face(["Neutral"] * 10, frames, 10, 10, fps=5)
    reading = crema_heads.predict_face(frames)
    assert state["model"] == "crema_face_head_v1"
    assert state["emotion"] == reading["emotion"].capitalize()
    assert state["confidence"] == pytest.approx(reading["confidence"])
    assert state["confidence"] == pytest.approx(state["probabilities"][reading["emotion"]])


def test_head_mode_timeline_comes_from_the_head_not_the_rules():
    """Before, the timeline was the rule labels while the emotion came from the head."""
    frames = _frames(10)
    labels, state = face._read_face(["Surprised"] * 10, frames, 10, 10, fps=5)
    head_labels = {l.capitalize() for l in crema_heads.labels()}
    assert len(labels) == 10
    assert set(labels) <= head_labels          # never the rule-only "Surprised"
    assert state["rule_emotion"] == "Surprised"
    assert state["rule_instability"] == 0.0
    assert 0.0 <= state["instability"] <= 1.0


def test_head_timeline_falls_back_to_rules_if_the_head_breaks(monkeypatch):
    frames = _frames(6)

    calls = {"n": 0}
    real = crema_heads.predict_face

    def flaky(window):
        calls["n"] += 1
        if calls["n"] > 1:               # clip reading works, window reading fails
            raise ValueError("boom")
        return real(window)

    monkeypatch.setattr(crema_heads, "predict_face", flaky)
    labels, state = face._read_face(["Sad"] * 6, frames, 6, 6, fps=5)
    assert state["model"] == "crema_face_head_v1"
    assert set(labels) == {"Sad"}        # rule timeline kept


def test_same_scale_either_way(monkeypatch):
    """Both readers give a probability in (0, 1] that the fusion engine accepts."""
    from src.streaming.emotion_state_manager import EmotionStateManager
    frames = _frames(10)
    _l, head_state = face._read_face(["Happy"] * 10, frames, 10, 10, fps=5)
    monkeypatch.setattr(crema_heads, "enabled", lambda: False)
    _l, rule_state = face._read_face(["Happy"] * 10, frames, 10, 10, fps=5)
    for state in (head_state, rule_state):
        assert 0.0 < state["confidence"] <= 1.0
        assert sum(state["probabilities"].values()) == pytest.approx(1.0)
        assert EmotionStateManager.usable(state) is state
