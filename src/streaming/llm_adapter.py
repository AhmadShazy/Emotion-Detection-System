"""
src/streaming/llm_adapter.py
=============================
Builds the final JSON payload for the LLM (contract v1.5).
Conversation history is managed by the LLM side; the two context blocks are
always emitted empty so the payload matches the shape that side parses.
"""

import re
from src.core.emotion_scores import round_distribution


def _contains(text: str, terms: list[str]) -> bool:
    """Match complete words, with explicit stems for inflected emotion words."""
    stems = {"annoy", "frustrat", "irritat", "stress", "regret", "panic"}
    return any(re.search(r"\b" + re.escape(term) + (r"\w*" if term in stems else "") + r"\b", text)
               for term in terms)


class LLMAdapter:
    def __init__(self):
        # Order matches the LLM side's sample payload. `empathetic` is in the
        # list only because that side expects the key: nothing in the input
        # module ever predicts it, so it is always 0.0 (see CONTRACT.md v1.5).
        self.all_emotions = [
            "happy", "sad", "angry", "surprised", "neutral",
            "empathetic", "concerned", "fear", "disgust",
            "shame", "guilt", "anxiety", "frustration",
            "joy", "calm",
        ]

    def map_emotion(self, base_emotion: str, text: str) -> str:
        base       = base_emotion.lower().strip()
        text_lower = text.lower()

        if base == "sad":
            if _contains(text_lower, ["overwhelmed", "stress", "anxious", "worried"]):
                return "anxiety"
            if _contains(text_lower, ["sorry", "regret", "my fault"]):
                return "guilt"
            if _contains(text_lower, ["ashamed", "embarrassed", "humiliated"]):
                return "shame"
            return "sad"

        elif base == "angry":
            if _contains(text_lower, ["annoy", "ugh", "frustrat", "irritat"]):
                return "frustration"
            if _contains(text_lower, ["gross", "ew", "disgusting"]):
                return "disgust"
            return "angry"

        elif base == "disgust":
            return "disgust"

        elif base == "happy":
            if _contains(text_lower, ["great", "amazing", "love", "wonderful", "fantastic"]):
                return "joy"
            return "happy"

        elif base == "neutral":
            if _contains(text_lower, ["fine", "okay", "alright", "chill"]):
                return "calm"
            if _contains(text_lower, ["hope", "wish", "care", "worried about"]):
                return "concerned"
            return "neutral"

        elif base == "fear":
            if _contains(text_lower, ["worry", "nervous", "anxious", "panic"]):
                return "anxiety"
            return "fear"

        elif base == "surprised":
            return "surprised"

        if base in self.all_emotions:
            return base

        return "neutral"

    def build_probabilities(
        self,
        mapped_emotion: str,
        original_confidence: float,
        emotion_probs: dict = None,
        base_emotion: str = None,
    ) -> dict:
        """Transfer a refined label's mass instead of duplicating its evidence.

        Temporal confidence is a separate strength score and must not replace
        one entry of the current-turn distribution. Neither set is calibrated.
        """
        core = ("happy", "sad", "angry", "surprised", "fear", "disgust", "neutral")
        probs = {label: 0.0 for label in self.all_emotions}
        if emotion_probs:
            for label in core:
                probs[label] = max(0.0, emotion_probs.get(label, 0.0))
        else:
            for label in core:
                probs[label] = 1.0 / len(core)

        source = base_emotion or mapped_emotion
        if source != mapped_emotion:
            probs[mapped_emotion] += probs[source]
            probs[source] = 0.0
        total = sum(probs.values())
        if total <= 0:
            for label in core:
                probs[label] = 1.0 / len(core)
            total = 1.0
        return round_distribution(probs)

    def analyze_tone(self, fusion_output: dict, raw_inputs: dict) -> tuple:
        text      = raw_inputs.get("text", "").lower()
        voice_raw = raw_inputs.get("voice_emotion", "neutral")
        voice     = voice_raw.lower().strip() if voice_raw else "neutral"
        anchor    = fusion_output.get("dominant_emotion", "neutral").lower()

        if fusion_output.get("confidence", 0.0) <= 0.0:
            return "neutral", 0.0

        if anchor in ["angry", "frustration", "disgust"]:
            if _contains(text, ["annoy", "ugh", "frustrat"]):
                return "frustrated", 0.85
            return "hostile" if voice == "angry" else "tense", 0.82

        elif anchor in ["anxiety", "fear"]:
            return "panicked" if voice in ["fear", "angry"] else "nervous", 0.80

        elif anchor in ["sad", "guilt", "shame"]:
            return "somber" if voice == "sad" else "reflective", 0.75

        elif anchor in ["happy", "joy", "surprised"]:
            if _contains(text, ["wow", "amazing", "incredible"]):
                return "amazed", 0.85
            return "excited" if voice in ["angry", "happy"] else "cheerful", 0.80

        elif anchor in ["calm", "neutral", "concerned"]:
            return "measured" if voice == "neutral" else "conversational", 0.75

        return "neutral", 0.70

    def process(
        self,
        fusion_output: dict,
        raw_inputs:    dict,
        context:       dict,
    ) -> dict:
        text          = raw_inputs.get("text", "")
        base_emotion  = fusion_output.get("dominant_emotion", "neutral").lower().strip()
        confidence    = fusion_output.get("confidence", 0.0)
        emotion_probs = fusion_output.get("emotion_probabilities", {})
        mapped_emotion = self.map_emotion(base_emotion, text) if confidence > 0 else base_emotion
        probs          = self.build_probabilities(mapped_emotion, confidence, emotion_probs, base_emotion)
        tone, tone_conf = self.analyze_tone(fusion_output, raw_inputs)

        session_id = context.get("session_id", "sess-unknown")
        request_id = context.get("request_id", "")
        timestamp  = raw_inputs.get("timestamp", "")

        # ── Conflict analysis ────────────────────────────────────────────────
        # The fusion engine detects when the face and the voice disagree, and
        # names the mismatch (masked_anger, suppressed_frustration,
        # masked_sadness, internal_sadness). It already re-weights the modalities
        # accordingly, so the result below always influenced dominant_emotion —
        # but until now the finding itself was discarded here and never reached
        # the LLM.
        #
        # It matters because "angry" and "hiding that they are angry" call for
        # very different replies, and the second is the case this system is
        # uniquely able to spot. Always emitted, with detected=false rather than
        # being absent, so consumers never have to check for the key.
        conflict = fusion_output.get("conflict_analysis") or {}

        return {
            "session_id": session_id,
            "request_id": request_id,
            "user_input": {
                "text":      text,
                "timestamp": timestamp,
            },
            "emotion_analysis": {
                "dominant_emotion":      mapped_emotion,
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
