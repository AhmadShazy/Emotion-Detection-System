"""
tests/test_smoothing.py
=======================
Smoothing of the emotion across the turns of one session (FYP 2 Phase 3,
flaw #8).

Before this, "temporal smoothing" only touched `confidence`. The label was the
plain winner of the current turn, so it could flip on every turn, and the
probabilities (this turn only) and the confidence (this turn plus history)
were on different bases. Now the scores themselves are smoothed per session
and the label, probabilities and confidence are all read from them.

What these tests pin down:
- one weak or ambiguous turn does not flip the label;
- a clear new emotion still changes the label on the very next turn;
- a moderate new emotion takes over within two turns (not sluggish);
- the first turn of a session is exactly what it was without smoothing, so
  the single-turn accuracy numbers cannot move;
- dominant_emotion is always a top-scoring label in emotion_probabilities;
- a turn with no usable evidence leaves the smoothing untouched;
- EMOTION_SMOOTHING_ALPHA=1.0 turns smoothing off.

Like test_fusion.py these run against EmotionStateManager directly: no models,
no server, milliseconds.
"""

import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.core import config
from src.core.emotion_labels import FAMILY
from src.streaming.emotion_state_manager import EmotionStateManager


# ── Helpers ───────────────────────────────────────────────────────────────────

def text_turn(**probabilities):
    """
    A text state with a full score vector, like build_text_state emits.
    The top label is reported as the emotion, its score as the confidence.
    """
    top = max(probabilities.items(), key=lambda x: x[1])
    return {"emotion": top[0], "confidence": top[1], "reliability": 1.0,
            "probabilities": dict(probabilities)}


def manager(**kwargs):
    """A manager with the documented defaults, independent of any .env file."""
    kwargs.setdefault("smoothing_alpha", 0.6)
    kwargs.setdefault("switch_score", 0.5)
    kwargs.setdefault("confidence_weight", 0.7)
    return EmotionStateManager(**kwargs)


def run(mgr, turns):
    return [mgr.fuse(t, None, None) for t in turns]


def family(result):
    return FAMILY[result["dominant_emotion"]]


SAD = text_turn(sadness=0.70, neutral=0.20)
# Leans neutral by a little: the kind of turn that used to flip the label.
WEAK_NEUTRAL = text_turn(neutral=0.45, sadness=0.40)
# A clear, strong new emotion.
CLEAR_JOY = text_turn(joy=0.80, neutral=0.10)
# A real but moderate new emotion.
MODERATE_ANGER = text_turn(anger=0.45, sadness=0.15, neutral=0.15)


# ── The flaw itself ───────────────────────────────────────────────────────────

def test_one_weak_turn_does_not_flip_the_label():
    results = run(manager(), [SAD, SAD, SAD, WEAK_NEUTRAL])
    assert [family(r) for r in results] == ["sad"] * 4


def test_without_smoothing_the_same_turn_did_flip():
    """The old behaviour, kept reachable with alpha = 1.0, shows the flip."""
    results = run(manager(smoothing_alpha=1.0), [SAD, SAD, SAD, WEAK_NEUTRAL])
    assert family(results[-1]) == "neutral"


def flips(labels):
    return sum(1 for a, b in zip(labels, labels[1:]) if a != b)


def test_alternating_near_ties_flip_far_less():
    """
    Turns that lean sad, neutral, sad, neutral by small margins after a clear
    sad turn. Without smoothing the label flips on every one of them. With it,
    the first several are held; only once the clear turn has faded far into
    the past does a run of perfectly alternating near-ties start to alternate
    again (a known limit of averaging: it damps noise, it is not a lock).
    """
    lean_sad = text_turn(sadness=0.42, neutral=0.38)
    lean_neutral = text_turn(neutral=0.42, sadness=0.38)
    turns = [SAD] + [lean_neutral, lean_sad] * 5
    smoothed = [family(r) for r in run(manager(), turns)]
    unsmoothed = [family(r) for r in run(manager(smoothing_alpha=1.0), turns)]

    assert flips(unsmoothed) == 10, unsmoothed
    assert smoothed[:5] == ["sad"] * 5, smoothed
    assert flips(smoothed) <= flips(unsmoothed) - 4, smoothed


# ── Not sluggish ──────────────────────────────────────────────────────────────

def test_a_strong_new_emotion_wins_at_once():
    results = run(manager(), [SAD, SAD, SAD, SAD, CLEAR_JOY])
    assert results[-1]["dominant_emotion"] == "joy"


def test_a_clear_new_emotion_restarts_smoothing_when_history_would_hold_it():
    """
    Half of this turn's evidence says angry, but it still carries some sadness,
    so the plain blend would keep "sad" (angry 0.30 vs sad 0.46). A clear new
    emotion must not wait, so the smoothing restarts from this turn.
    """
    clear_anger = text_turn(anger=0.50, sadness=0.30)
    results = run(manager(), [SAD, SAD, SAD, clear_anger])
    last = results[-1]
    assert last["dominant_emotion"] == "angry"
    assert last["smoothing_restarted"] is True
    # Reported on its own evidence, not diluted by the sad history it replaced.
    assert last["emotion_probabilities"]["angry"] > last["emotion_probabilities"]["sad"]

    no_restart = manager(switch_score=0.9)
    held = run(no_restart, [SAD, SAD, SAD, clear_anger])[-1]
    assert family(held) == "sad" and held["smoothing_restarted"] is False


def test_a_moderate_new_emotion_takes_over_within_two_turns():
    results = run(manager(), [SAD, SAD, SAD, MODERATE_ANGER, MODERATE_ANGER])
    assert family(results[3]) == "sad"      # one moderate turn is held...
    assert family(results[4]) == "angry"    # ...two in a row take over


def test_the_switch_threshold_comes_from_the_constructor_or_config():
    default = EmotionStateManager()
    assert default.smoothing_alpha == config.EMOTION_SMOOTHING_ALPHA
    assert default.switch_score == config.EMOTION_SWITCH_SCORE
    assert default.confidence_weight == config.CONFIDENCE_CURRENT_WEIGHT


# ── First turn is untouched ───────────────────────────────────────────────────

@pytest.mark.parametrize("turn", [SAD, WEAK_NEUTRAL, CLEAR_JOY, MODERATE_ANGER,
                                  text_turn(remorse=0.30, sadness=0.30),
                                  text_turn(confusion=0.10)])
def test_first_turn_is_identical_with_or_without_smoothing(turn):
    smoothed = manager().fuse(turn, None, None)
    plain = manager(smoothing_alpha=1.0).fuse(turn, None, None)
    for key in ("dominant_emotion", "dominant_family", "confidence",
                "emotion_probabilities"):
        assert smoothed[key] == plain[key], key
    assert smoothed["smoothing_restarted"] is False


# ── Label, probabilities and confidence agree ─────────────────────────────────

MIXED_SESSION = [SAD, WEAK_NEUTRAL, CLEAR_JOY, MODERATE_ANGER, SAD,
                 text_turn(fear=0.35, nervousness=0.30), WEAK_NEUTRAL,
                 MODERATE_ANGER, MODERATE_ANGER, CLEAR_JOY]


def test_dominant_emotion_is_always_a_top_scoring_label():
    for i, result in enumerate(run(manager(), MIXED_SESSION)):
        probs = result["emotion_probabilities"]
        assert probs[result["dominant_emotion"]] == max(probs.values()), (
            f"turn {i}: {result['dominant_emotion']} is not the top score in {probs}"
        )


def test_probabilities_still_sum_to_one_on_every_turn():
    for i, result in enumerate(run(manager(), MIXED_SESSION)):
        total = sum(result["emotion_probabilities"].values())
        assert abs(total - 1.0) <= 0.02, f"turn {i}: sums to {total}"
        assert 0.0 <= result["confidence"] <= 1.0


def test_confidence_is_built_from_the_reported_scores():
    """
    confidence = 0.7 * smoothed family score + 0.3 * share of recent turns.
    On a held turn the smoothed sad score is below the first turn's, so the
    confidence must drop with it even though the label stays sad.
    """
    mgr = manager()
    first = mgr.fuse(SAD, None, None)
    held = mgr.fuse(WEAK_NEUTRAL, None, None)
    assert family(held) == "sad"
    expected = round(0.7 * (0.6 * 0.40 + 0.4 * 0.70) + 0.3 * (1 / 5), 2)
    assert held["confidence"] == expected
    assert held["confidence"] < first["confidence"]


def test_repeated_identical_turns_keep_the_documented_rise():
    """CONTRACT.md: a reading repeated four times climbs 0.63 -> 0.69 -> 0.75 -> 0.81."""
    turn = {"emotion": "sad", "confidence": 0.9, "reliability": 1.0}
    run_conf = [r["confidence"] for r in run(manager(), [turn] * 4)]
    assert run_conf == [0.63, 0.69, 0.75, 0.81]


# ── Missing evidence and switches ─────────────────────────────────────────────

def test_a_turn_with_no_evidence_leaves_smoothing_untouched():
    mgr = manager()
    mgr.fuse(SAD, None, None)
    before = dict(mgr.smoothed_scores)
    empty = mgr.fuse(None, None, None)
    assert empty["confidence"] == 0.0
    assert mgr.smoothed_scores == before
    assert family(mgr.fuse(WEAK_NEUTRAL, None, None)) == "sad"


def test_sessions_do_not_share_smoothing():
    a, b = manager(), manager()
    run(a, [SAD, SAD, SAD])
    assert family(b.fuse(WEAK_NEUTRAL, None, None)) == "neutral"


# ── Config parsing ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("0.4", 0.4), ("1", 1.0), ("0", 0.0),
    ("abc", 0.6), ("1.5", 0.6), ("-0.1", 0.6),
])
def test_fraction_settings_reject_bad_values(monkeypatch, raw, expected):
    monkeypatch.setenv("TEST_SMOOTHING_FRACTION", raw)
    assert config._env_fraction("TEST_SMOOTHING_FRACTION", 0.6) == expected
