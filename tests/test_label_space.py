"""
tests/test_label_space.py
=========================
The shared label space (src/core/emotion_labels.py) and the "unavailable"
modality value (contract v1.6).

Two flaws are guarded here:
  * the lossy 28 -> 7 -> 15 round trip, where guilt, shame, anxiety and
    frustration were guessed back from transcript keywords, and
  * a missing voice or face being reported to the tone rules as "neutral",
    which stopped text mode from ever producing tones like hostile or somber.
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.emotion_labels import (
    CORE_LABELS, FAMILY, PAYLOAD_LABELS, SOURCE_TO_LABEL, UNAVAILABLE,
    family_of, is_available, to_payload_label,
)
from src.streaming.emotion_state_manager import EmotionStateManager
from src.streaming.llm_adapter import LLMAdapter
from src.streaming.unified_pipeline import (
    build_text_state, process_and_print_unified_json, raw_modality_label,
)

GO_EMOTIONS = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
)

# The 7-class mapping exactly as EmotionStateManager._align_emotion had it
# before the shared table (dev @ 2551af4). The family decision, and so the
# locked 7-class accuracy, must not move.
LEGACY_SEVEN = {
    **dict.fromkeys(["hap", "happy", "joy", "excitement", "amusement", "optimism",
                     "admiration", "approval", "caring", "desire", "gratitude",
                     "love", "pride", "relief"], "happy"),
    **dict.fromkeys(["ang", "angry", "anger", "annoyance", "disapproval",
                     "frustration"], "angry"),
    "disgust": "disgust",
    **dict.fromkeys(["sad", "sadness", "grief", "disappointment", "remorse",
                     "embarrassment"], "sad"),
    **dict.fromkeys(["fear", "nervousness", "anxiety"], "fear"),
    **dict.fromkeys(["surprised", "surprise", "realization", "confusion",
                     "curiosity"], "surprised"),
    **dict.fromkeys(["neu", "neutral", "calm"], "neutral"),
}


def text_only(label, score=0.8):
    return {"emotion": label, "confidence": score, "reliability": 1.0}


# ── The mapping table ─────────────────────────────────────────────────────────

def test_every_go_emotions_label_is_in_the_table():
    missing = [label for label in GO_EMOTIONS if label not in SOURCE_TO_LABEL]
    assert not missing


@pytest.mark.parametrize("label", sorted(LEGACY_SEVEN))
def test_family_decision_is_unchanged_for_every_known_label(label):
    assert family_of(label) == LEGACY_SEVEN[label]


def test_every_target_is_a_payload_label_with_one_family():
    for target in SOURCE_TO_LABEL.values():
        assert target in PAYLOAD_LABELS
        assert FAMILY[target] in CORE_LABELS


@pytest.mark.parametrize("source,expected", [
    ("remorse", "guilt"), ("embarrassment", "shame"), ("nervousness", "anxiety"),
    ("annoyance", "frustration"), ("excitement", "joy"), ("sadness", "sad"),
    ("Happy", "happy"), ("Surprised", "surprised"), ("neu", "neutral"),
])
def test_model_labels_map_straight_to_payload_labels(source, expected):
    assert to_payload_label(source) == expected


def test_unknown_label_falls_back_to_neutral_and_is_logged(capsys):
    assert to_payload_label("bewilderment") == "neutral"
    assert "Unmapped label" in capsys.readouterr().out


# ── Fusion names the specific label without keywords ──────────────────────────

@pytest.mark.parametrize("go_label,expected", [
    ("remorse", "guilt"), ("embarrassment", "shame"),
    ("nervousness", "anxiety"), ("annoyance", "frustration"),
])
def test_specific_labels_survive_without_trigger_words(go_label, expected):
    """'I wish I hadn't done that' has no 'sorry'/'regret'; remorse still means guilt."""
    state = build_text_state("I wish I had not done that",
                             [{"label": go_label, "score": 0.7}])
    fused = EmotionStateManager().fuse(state, None, None)
    payload = LLMAdapter().process(fused, {"text": "I wish I had not done that",
                                           "voice_emotion": UNAVAILABLE}, {})
    assert payload["emotion_analysis"]["dominant_emotion"] == expected


def test_family_wins_before_the_label_inside_it_is_chosen():
    """neutral 0.45 vs sadness 0.30 + remorse 0.25: the sad family (0.55) wins."""
    state = text_only("neutral", 0.45)
    state["probabilities"] = {"neutral": 0.45, "sadness": 0.30, "remorse": 0.25}
    fused = EmotionStateManager().fuse(state, None, None)
    assert fused["dominant_family"] == "sad"
    assert fused["dominant_emotion"] == "sad"
    probs = fused["emotion_probabilities"]
    assert probs["sad"] == max(probs.values())
    assert probs["guilt"] == 0.0  # folded into the named label of its family


def test_runner_up_family_keeps_its_specific_labels():
    state = text_only("joy", 0.5)
    state["probabilities"] = {"joy": 0.5, "nervousness": 0.3, "neutral": 0.2}
    probs = EmotionStateManager().fuse(state, None, None)["emotion_probabilities"]
    assert probs["anxiety"] > 0.2
    assert probs["joy"] == max(probs.values())


def test_history_counts_the_family_not_the_label():
    """sad then guilt is the same emotion persisting, not a flip."""
    manager = EmotionStateManager()
    manager.fuse(text_only("sadness"), None, None)
    second = manager.fuse(text_only("remorse"), None, None)
    assert second["dominant_emotion"] == "guilt"
    assert second["emotion_dynamics"]["volatility"] == 0.0
    assert second["confidence"] > EmotionStateManager().fuse(
        text_only("remorse"), None, None)["confidence"]


def test_dominant_is_always_the_largest_payload_score():
    rng = random.Random(7)
    voice_labels = ["Happy", "Angry", "Sad", "Neutral"]
    for _ in range(2000):
        picks = rng.sample(GO_EMOTIONS, 4)
        text = text_only(picks[0], rng.random())
        text["probabilities"] = {label: rng.random() for label in picks}
        voice = {"emotion": rng.choice(voice_labels), "confidence": rng.random(),
                 "reliability": 1.0}
        fused = EmotionStateManager().fuse(text, voice if rng.random() < 0.5 else None, None)
        payload = LLMAdapter().process(fused, {"text": "", "voice_emotion": UNAVAILABLE}, {})
        emotion = payload["emotion_analysis"]
        probs = emotion["emotion_probabilities"]
        assert set(probs) == set(PAYLOAD_LABELS)
        assert probs["empathetic"] == 0.0
        assert sum(probs.values()) == pytest.approx(1.0)
        assert probs[emotion["dominant_emotion"]] == max(probs.values())


# ── Missing modality is "unavailable", not "neutral" ─────────────────────────

@pytest.mark.parametrize("raw,expected", [
    (None, False), ("", False), ("N/A", False), ("unavailable", False),
    ("neutral", True), ("Angry", True),
])
def test_is_available(raw, expected):
    assert is_available(raw) is expected


def test_missing_or_unusable_state_is_reported_unavailable():
    assert raw_modality_label(None, "neutral") == UNAVAILABLE
    zero = {"emotion": "Angry", "confidence": 0.0, "reliability": 1.0}
    assert raw_modality_label(zero, "Angry") == UNAVAILABLE
    real = {"emotion": "Neutral", "confidence": 0.7, "reliability": 1.0}
    assert raw_modality_label(real, "Neutral") == "Neutral"
    assert raw_modality_label(real, None) == "Neutral"


def _text_payload(label, score=0.9, text="placeholder"):
    state = build_text_state(text, [{"label": label, "score": score}])
    return process_and_print_unified_json(
        text_state=state, voice_state=None, face_state=None, raw_text=text,
        voice_emo_raw="neutral", face_emo_raw="neutral",  # stale callers
        session_id=None,
    )


@pytest.mark.parametrize("label,tone", [
    ("anger", "hostile"), ("sadness", "somber"), ("fear", "panicked"),
    ("joy", "excited"), ("neutral", "measured"),
])
def test_strong_text_alone_can_carry_the_intense_tones(label, tone):
    """Before v1.6 text mode passed a 'neutral' voice: anger was always 'tense'."""
    assert _text_payload(label)["tone_analysis"]["tone"] == tone


@pytest.mark.parametrize("label,tone", [
    ("anger", "tense"), ("sadness", "reflective"), ("fear", "nervous"),
])
def test_weak_text_alone_keeps_the_milder_tones(label, tone):
    assert _text_payload(label, score=0.3)["tone_analysis"]["tone"] == tone


def test_guilt_reads_as_reflective_without_a_voice():
    assert _text_payload("remorse")["tone_analysis"]["tone"] == "reflective"


def test_a_real_neutral_voice_still_counts_as_a_voice():
    tone = LLMAdapter().analyze_tone(
        {"dominant_emotion": "angry", "confidence": 0.6,
         "emotion_probabilities": {"angry": 0.9}},
        {"text": "", "voice_emotion": "Neutral"})
    assert tone[0] == "tense"


# ── Tone fixes that fall out of using specific labels ────────────────────────

def test_confusion_is_not_cheerful():
    assert _text_payload("confusion")["tone_analysis"]["tone"] == "conversational"


def test_positive_words_in_an_angry_voice_are_not_excited():
    """'It is fine, really.' with an angry voice used to come out 'excited'."""
    tone = LLMAdapter().analyze_tone(
        {"dominant_emotion": "happy", "confidence": 0.4,
         "emotion_probabilities": {"happy": 0.5, "angry": 0.4}},
        {"text": "it is fine, really.", "voice_emotion": "Angry"})
    assert tone[0] == "tense"


# ── Weak readings get a mild tone ────────────────────────────────────────────

def _tone(emotion, confidence, voice, conflict=False):
    return LLMAdapter().analyze_tone(
        {"dominant_emotion": emotion, "confidence": confidence,
         "emotion_probabilities": {emotion: 0.9},
         "conflict_analysis": {"detected": conflict}},
        {"text": "i guess so.", "voice_emotion": voice})[0]


@pytest.mark.parametrize("emotion,voice,strong,mild", [
    ("happy", "Happy", "excited", "cheerful"),
    ("angry", "Angry", "hostile", "tense"),
    ("sad", "Sad", "somber", "reflective"),
    ("fear", "Angry", "panicked", "nervous"),
])
def test_weak_readings_get_the_mild_tone(emotion, voice, strong, mild):
    assert _tone(emotion, 0.60, voice) == strong
    assert _tone(emotion, 0.18, voice) == mild


def test_conflict_keeps_its_tone_at_low_confidence():
    """Conflict confidence is low by construction; the tone is the signal."""
    assert _tone("angry", 0.30, "Angry", conflict=True) == "hostile"
