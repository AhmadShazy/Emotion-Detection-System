"""
schemas/emotion.py
Request and response models. The response matches contract v1.6.1, the shape the
LLM side parses (see contract/CONTRACT.md).
"""

from __future__ import annotations
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


# ── REQUEST MODELS ────────────────────────────────────────────────────────────

class TextAnalysisRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The raw text to analyze for emotion.",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID. Omit on first request.",
    )
    request_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description=(
            "Optional ID for this turn, echoed back unchanged in the payload. "
            "Omit it and the server generates one (turn- + 12 hex characters)."
        ),
    )

    class Config:
        json_schema_extra = {
            "example": {
                "text": "I feel really happy today!",
                "session_id": "sess-a1b2c3d4",
                "request_id": "turn-001"
            }
        }


# ── NESTED SUB-MODELS ─────────────────────────────────────────────────────────

class UserInput(BaseModel):
    text: str = Field(description="Submitted text.")
    timestamp: str = Field(
        description="ISO-8601 with an explicit offset, e.g. 2026-12-11T12:10:00+05:00."
    )


class EmotionAnalysis(BaseModel):
    dominant_emotion: str = Field(description="Top emotion after fusion.")
    confidence: float = Field(ge=0.0, le=1.0)
    dominant_confidence: float = Field(
        ge=0.0, le=1.0, description="Always equal to confidence."
    )
    emotion_probabilities: Dict[str, float] = Field(
        description="Scores across 15 emotion classes; `empathetic` is always 0.0."
    )


class ToneAnalysis(BaseModel):
    tone: str = Field(description="e.g. 'cheerful', 'somber', 'measured'.")
    confidence: float = Field(ge=0.0, le=1.0)


class ConflictAnalysis(BaseModel):
    """
    Reports a mismatch between what the face shows and what the voice conveys.

    This is the signal that distinguishes someone who IS angry from someone who
    is HIDING that they are angry — the two call for very different replies.
    Always present; `detected` is false when the signals agree or when fewer
    than two of them were available.
    """
    detected: bool = Field(
        description="True when the face and voice point at different emotions."
    )
    type: str = Field(
        description=(
            "Which mismatch was found: 'masked_anger' (happy face, angry voice), "
            "'suppressed_frustration' (neutral face, angry voice), "
            "'masked_sadness' (happy face, sad voice), "
            "'internal_sadness' (sad face, neutral voice), or 'none'."
        ),
        examples=["masked_anger"],
    )
    details: str = Field(
        description="Human-readable explanation. Empty string when none was detected.",
        examples=["Face appears happy but voice indicates anger."],
    )


class ContextBlock(BaseModel):
    """Always empty: conversation memory is kept by the LLM side."""
    conversation_history: List[Any] = Field(default_factory=list)


class ConversationContext(BaseModel):
    """Always empty: conversation memory is kept by the LLM side."""
    turns: List[Any] = Field(default_factory=list)


# ── UNIFIED RESPONSE MODEL ────────────────────────────────────────────────────

class UnifiedEmotionResponse(BaseModel):
    """
    The payload every mode emits — text, voice, multimodal and live stream all
    return this identical shape, so the LLM side needs only one parser.

    See contract/CONTRACT.md for the full field reference, and
    tests/test_contract.py for the invariants this shape guarantees.
    """
    session_id: str
    request_id: str
    user_input: UserInput
    emotion_analysis: EmotionAnalysis
    tone_analysis: ToneAnalysis
    conflict_analysis: ConflictAnalysis
    context: ContextBlock
    conversation_context: ConversationContext

    class Config:
        extra = "allow"
        json_schema_extra = {
            # A real payload (contract/payloads/conflict_masked_anger.json):
            # someone saying "It is fine, really." with an angry voice and a
            # smiling face. dominant_emotion is always a top-scoring label of
            # emotion_probabilities; the label, the probabilities and the
            # confidence all come from the same scores, smoothed across the
            # session's turns (this is a first turn, so nothing is blended).
            "example": {
                "session_id": "sess-mock-conflict",
                "request_id": "turn-mock-conflict",
                "user_input": {
                    "text": "It is fine, really.",
                    "timestamp": "2026-08-22T12:48:10+05:00"
                },
                "emotion_analysis": {
                    "dominant_emotion": "angry",
                    "confidence": 0.31,
                    "dominant_confidence": 0.31,
                    "emotion_probabilities": {
                        "happy": 0.36, "sad": 0.02, "angry": 0.47,
                        "surprised": 0.02, "neutral": 0.09, "empathetic": 0.0,
                        "concerned": 0.0, "fear": 0.02, "disgust": 0.02,
                        "shame": 0.0, "guilt": 0.0, "anxiety": 0.0,
                        "frustration": 0.0, "joy": 0.0, "calm": 0.0
                    }
                },
                "tone_analysis": {
                    "tone": "hostile",
                    "confidence": 0.82
                },
                "conflict_analysis": {
                    "detected": True,
                    "type": "masked_anger",
                    "details": "Face appears happy but voice indicates anger."
                },
                "context": {"conversation_history": []},
                "conversation_context": {"turns": []}
            }
        }


# Nothing below this point. VoiceAnalysisResponse, MultimodalSessionStarted,
# MultimodalStartRequest, MultimodalStopRequest and ErrorResponse used to live
# here and were removed: all five had zero references anywhere in the codebase.
# They described the /analyze/multimodal/start and /stop endpoints, which no
# longer exist — multimodal analysis became the /analyze/video upload and the
# /ws/stream live call during Phases 3 and 4.
#
# If error responses ever need a typed shape with a machine-readable code, add
# it back then. Keeping an unused model against a maybe is how a schema file
# stops describing the API it is supposed to document.