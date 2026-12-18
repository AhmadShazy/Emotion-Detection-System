"""
src/streaming/llm_adapter.py
=============================
Builds the final JSON payload for the LLM (contract v1.6).
Conversation history is managed by the LLM side; the two context blocks are
always emitted empty so the payload matches the shape that side parses.

Since v1.6 this file no longer decides WHICH emotion the user feels. Fusion
already reports a payload label (guilt, anxiety, frustration, ...) mapped once
through the shared table in src/core/emotion_labels.py. The old keyword
re-guessing (map_emotion: "sad" + the word "sorry" -> guilt) is gone.
"""

import re
from src.core.emotion_labels import (
    FAMILY, NEVER_PREDICTED, PAYLOAD_LABELS, UNAVAILABLE, family_of, is_available,
)
from src.core.emotion_scores import round_distribution


# Word stems that may take an ending ("annoyed", "frustrating"). Only stems a
# tone rule below actually asks for are listed: "irritat", "stress", "regret"
# and "panic" were left over from the keyword guessing removed in v1.6 and no
# rule used them any more (flaw #12).
_STEMS = {"annoy", "frustrat"}


def _contains(text: str, terms: list[str]) -> bool:
    """Match complete words, with explicit stems for inflected emotion words."""
    stems = _STEMS
    return any(re.search(r"\b" + re.escape(term) + (r"\w*" if term in stems else "") + r"\b", text)
               for term in terms)


# A text-only reading is "strong" when its family holds at least this share of
# the current turn's scores. Only then may text alone produce the intense
# tones (hostile, somber, panicked). Hand-set heuristic, not tuned on data.
STRONG_TEXT_SHARE = 0.5

# Below this fused confidence the reading is weak (CONTRACT.md tells the LLM
# not to build a reply around it), so an intense tone is softened to its mild
# partner. Conflict payloads are exempt: their confidence is low by
# construction and the tone there is the point. Hand-set, matches the 0.35
# line in CONTRACT.md's confidence table.
WEAK_CONFIDENCE = 0.35
MILD_TONE = {
    "hostile":  "tense",
    "panicked": "nervous",
    "somber":   "reflective",
    "excited":  "cheerful",
    "amazed":   "cheerful",
}


class LLMAdapter:
    def __init__(self):
        # Order matches the LLM side's sample payload. `empathetic` is in the
        # list only because that side expects the key: nothing in the input
        # module ever predicts it, so it is always 0.0 (see CONTRACT.md).
        self.all_emotions = list(PAYLOAD_LABELS)

    def build_probabilities(self, emotion_probs: dict | None) -> dict:
        """The 15-key distribution, taken from fusion as it is.

        Fusion already scores every payload label (see emotion_labels.py), so
        nothing is moved or invented here. This only guarantees the shape the
        contract promises: all 15 keys, `empathetic` at 0.0, summing to 1.
        Neither the scores nor the confidence are calibrated.
        """
        probs = {label: 0.0 for label in self.all_emotions}
        if emotion_probs:
            for label, value in emotion_probs.items():
                if label in probs and label not in NEVER_PREDICTED:
                    probs[label] = max(0.0, float(value))
        if sum(probs.values()) <= 0:
            core = sorted(set(FAMILY.values()))
            for label in core:
                probs[label] = 1.0 / len(core)
        return round_distribution(probs)

    @staticmethod
    def _family_share(probs: dict, family: str) -> float:
        return sum(v for k, v in probs.items() if FAMILY.get(k) == family)

    def analyze_tone(self, fusion_output: dict, raw_inputs: dict) -> tuple:
        """How the user is saying it, softened when the reading is weak.

        A weak reading (confidence below WEAK_CONFIDENCE, no conflict) never
        gets an intense tone: "I guess so." with a faintly happy voice was
        coming out "excited" at confidence 0.18.
        """
        tone, score = self._raw_tone(fusion_output, raw_inputs)
        conflict = (fusion_output.get("conflict_analysis") or {}).get("detected", False)
        weak = 0.0 < fusion_output.get("confidence", 0.0) < WEAK_CONFIDENCE
        if weak and not conflict and tone in MILD_TONE:
            return MILD_TONE[tone], score
        return tone, score

    def _raw_tone(self, fusion_output: dict, raw_inputs: dict) -> tuple:
        """How the user is saying it. Uncalibrated, rule-based.

        `voice_emotion` is the voice model's raw label, or "unavailable" when
        no usable voice reading exists (text mode, silence, SER failure).
        Before v1.6 a missing voice was passed in as "neutral", so a text-only
        turn was judged as if it had been SPOKEN calmly: angry text could only
        ever be "tense" and sad text only "reflective". Now text alone can
        carry the tone when its reading is strong.
        """
        text      = raw_inputs.get("text", "").lower()
        voice_raw = raw_inputs.get("voice_emotion", UNAVAILABLE)
        has_voice = is_available(voice_raw)
        voice     = family_of(voice_raw) if has_voice else UNAVAILABLE
        emotion   = fusion_output.get("dominant_emotion", "neutral").lower().strip()
        family    = FAMILY.get(emotion, family_of(emotion) or "neutral")
        probs     = fusion_output.get("emotion_probabilities") or {}
        strong    = self._family_share(probs, family) >= STRONG_TEXT_SHARE

        if fusion_output.get("confidence", 0.0) <= 0.0:
            return "neutral", 0.0

        # Every one of the seven families has its own branch below, and the
        # last one (neutral) has no condition, so every input gets a tone.
        # tests/test_tone_rules.py walks every label fusion can produce against
        # every voice label and fails if any tone becomes unreachable.
        if family in ("angry", "disgust"):
            if emotion == "frustration" or _contains(text, ["annoy", "ugh", "frustrat"]):
                return "frustrated", 0.85
            if has_voice:
                return ("hostile" if voice == "angry" else "tense"), 0.82
            return ("hostile" if strong and family == "angry" else "tense"), 0.82

        if family == "fear":
            if has_voice:
                # The voice model has four classes (happy, angry, sad,
                # neutral) and never says "fear", so the old test
                # `voice in ("fear", "angry")` had a branch that could not
                # fire. A raised (angry-sounding) voice is the only "panic"
                # signal the voice can give.
                return ("panicked" if voice == "angry" else "nervous"), 0.80
            return ("panicked" if strong and emotion == "fear" else "nervous"), 0.80

        if family == "sad":
            if has_voice:
                return ("somber" if voice == "sad" else "reflective"), 0.75
            # guilt and shame look inward: reflective unless the voice is sad.
            return ("somber" if strong and emotion == "sad" else "reflective"), 0.75

        if family == "happy":
            if has_voice and voice == "angry":
                # Positive words in an angry voice ("fine, really") read as
                # strained, not excited. Used to return "excited".
                return "tense", 0.75
            if _contains(text, ["wow", "amazing", "incredible"]):
                return "amazed", 0.85
            if has_voice:
                return ("excited" if voice == "happy" else "cheerful"), 0.80
            return ("excited" if strong and emotion == "joy" else "cheerful"), 0.80

        if family == "surprised":
            if has_voice and voice == "angry":
                return "tense", 0.75
            if _contains(text, ["wow", "amazing", "incredible"]) or voice == "happy":
                return "amazed", 0.80
            # Mostly confusion, curiosity or realization: not cheerful.
            return "conversational", 0.75

        # Neutral family (neutral, and the calm/concerned keys no model
        # produces). This used to be `if family == "neutral":` followed by a
        # fallback `return "neutral", 0.70` that no input could reach: every
        # label belongs to one of the seven families handled above. The
        # "neutral" tone is still produced, by the no-evidence case at the top.
        # No voice reads as measured, the same as a level voice.
        if not has_voice or voice == "neutral":
            return "measured", 0.75
        return "conversational", 0.75

    def process(
        self,
        fusion_output: dict,
        raw_inputs:    dict,
        context:       dict,
    ) -> dict:
        text            = raw_inputs.get("text", "")
        dominant        = fusion_output.get("dominant_emotion", "neutral").lower().strip()
        if dominant not in self.all_emotions or dominant in NEVER_PREDICTED:
            dominant = family_of(dominant) or "neutral"
        confidence      = fusion_output.get("confidence", 0.0)
        probs           = self.build_probabilities(fusion_output.get("emotion_probabilities"))
        tone, tone_conf = self.analyze_tone(fusion_output, raw_inputs)

        session_id = context.get("session_id", "sess-unknown")
        request_id = context.get("request_id", "")
        timestamp  = raw_inputs.get("timestamp", "")

        # ── Conflict analysis ────────────────────────────────────────────────
        # The fusion engine detects when the face and the voice disagree, and
        # names the mismatch (masked_anger, suppressed_frustration,
        # masked_sadness, internal_sadness). It already re-weights the modalities
        # accordingly, so the result below always influenced dominant_emotion.
        #
        # It matters because "angry" and "hiding that they are angry" call for
        # very different replies. Always emitted, with detected=false rather
        # than being absent, so consumers never have to check for the key.
        conflict = fusion_output.get("conflict_analysis") or {}

        return {
            "session_id": session_id,
            "request_id": request_id,
            "user_input": {
                "text":      text,
                "timestamp": timestamp,
            },
            "emotion_analysis": {
                "dominant_emotion":      dominant,
                "confidence":            confidence,
                # Same value as confidence; the LLM side reads this name.
                "dominant_confidence":   confidence,
                "emotion_probabilities": probs,
            },
            "tone_analysis": {
                "tone":       tone,
                "confidence": tone_conf,
            },
            "conflict_analysis": {
                "detected": bool(conflict.get("detected", False)),
                "type":     str(conflict.get("type", "none")),
                "details":  str(conflict.get("details", "")),
            },
            # Conversation memory lives on the LLM side. Both blocks are part of
            # the shape it parses, so they are always present and always empty.
            "context": {
                "conversation_history": [],
            },
            "conversation_context": {
                "turns": [],
            },
        }
