"""
tests/test_tone_rules.py
========================
Guards against dead tone rules (flaw #12).

Before v1.6 the tone rules checked labels such as frustration, anxiety, guilt,
calm and concerned, but they were handed the 7-family fused label, so those
branches could never run. v1.6 fixed the labels; this file keeps it fixed.

The test walks every label fusion can actually produce against every label the
voice model can actually produce (plus "unavailable"), with and without the
keyword triggers, strong and weak text, and checks that:

  * every input gets one of the 13 tones CONTRACT.md lists, and
  * every one of those 13 tones is reachable by some realistic input,

so a rule that can never fire, or a tone the contract promises but the code
never says, makes the suite fail.
"""

import itertools
import re
from pathlib import Path

import pytest

from src.core.emotion_labels import FAMILY, SCORED_LABELS, UNAVAILABLE
from src.streaming.llm_adapter import LLMAdapter

CONTRACT = Path(__file__).resolve().parent.parent / "contract" / "CONTRACT.md"

# The SpeechBrain IEMOCAP voice model's four labels, as ser_engine returns them,
# plus the two the six-class voice reading adds (VOICE_CLASSES, flaw #7).
VOICE_LABELS = ("Happy", "Angry", "Neutral", "Sad", "Fear", "Disgust")

# calm and concerned stay payload keys, but no model maps to them (see
# src/core/emotion_labels.py), so fusion never names them.
FUSION_LABELS = tuple(l for l in SCORED_LABELS if l not in ("calm", "concerned"))

TEXTS = ("", "ugh, this is so annoying", "wow, that is amazing")


def _contract_tones() -> set:
    """The tone list from the code block under `tone_analysis.tone`."""
    text = CONTRACT.read_text(encoding="utf-8")
    section = text.split("### `tone_analysis.tone`", 1)[1]
    block = section.split("```", 2)[1]
    return set(re.findall(r"[a-z]+", block))


def _all_tones():
    adapter = LLMAdapter()
    produced = {}
    for emotion, voice, text, strong, confidence, conflict in itertools.product(
        FUSION_LABELS, (UNAVAILABLE,) + VOICE_LABELS, TEXTS,
        (True, False), (0.0, 0.2, 0.7), (False, True),
    ):
        fusion = {
            "dominant_emotion": emotion,
            "confidence": confidence,
            "emotion_probabilities": {emotion: 0.8 if strong else 0.3},
            "conflict_analysis": {"detected": conflict},
        }
        tone, score = adapter.analyze_tone(
            fusion, {"text": text, "voice_emotion": voice})
        produced.setdefault(tone, []).append((emotion, voice, text, strong, confidence))
        assert isinstance(tone, str) and 0.0 <= score <= 1.0
    return produced


def test_contract_lists_thirteen_tones():
    assert len(_contract_tones()) == 13


def test_every_tone_is_one_the_contract_lists():
    assert set(_all_tones()) <= _contract_tones()


def test_every_contract_tone_is_reachable():
    """No dead rule: each promised tone comes out for some realistic input."""
    missing = _contract_tones() - set(_all_tones())
    assert not missing, f"tones no input can produce: {sorted(missing)}"


@pytest.mark.parametrize("family", sorted(set(FAMILY.values())))
def test_every_family_has_its_own_tones(family):
    """Each family reaches a tone with a voice and without one."""
    adapter = LLMAdapter()
    label = family
    with_voice = {adapter.analyze_tone(
        {"dominant_emotion": label, "confidence": 0.7,
         "emotion_probabilities": {label: 0.8}},
        {"text": "", "voice_emotion": v})[0] for v in VOICE_LABELS}
    text_only = adapter.analyze_tone(
        {"dominant_emotion": label, "confidence": 0.7,
         "emotion_probabilities": {label: 0.8}},
        {"text": "", "voice_emotion": UNAVAILABLE})[0]
    assert "neutral" not in with_voice | {text_only}


def test_fear_with_angry_or_fearful_voice_is_panicked_and_other_voices_nervous():
    """A raised or (six-class voice) frightened voice reads panicked."""
    adapter = LLMAdapter()
    fusion = {"dominant_emotion": "fear", "confidence": 0.7,
              "emotion_probabilities": {"fear": 0.8}}
    tones = {v: adapter.analyze_tone(fusion, {"text": "", "voice_emotion": v})[0]
             for v in VOICE_LABELS}
    assert tones == {"Happy": "nervous", "Angry": "panicked",
                     "Neutral": "nervous", "Sad": "nervous",
                     "Fear": "panicked", "Disgust": "nervous"}


def test_unused_keyword_stems_are_gone():
    """Stems from the removed keyword guessing no longer linger in the matcher."""
    from src.streaming import llm_adapter
    assert llm_adapter._STEMS == {"annoy", "frustrat"}
