"""
routers/text.py

POST /analyze/text
Chain:
    TextAnalysisRequest.text
        → process_text_emotion()
        → process_and_print_unified_json()
              (also queues the payload for LLM_ENDPOINT_URL through
               src/streaming/llm_forwarder.py, the same as every other mode)
        → return UnifiedEmotionResponse
"""

import sys
import os
import asyncio

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import APIRouter, HTTPException

from schemas.emotion import TextAnalysisRequest, UnifiedEmotionResponse
from src.interactive_modes import process_text_emotion
from src.core.emotion_labels import UNAVAILABLE
from src.streaming.unified_pipeline import process_and_print_unified_json
from routers.errors import server_error, check_session_id, text_model_unavailable
from src.core.model_registry import registry

router = APIRouter()


@router.post(
    "/text",
    response_model=UnifiedEmotionResponse,
    summary="Text Emotion Analysis",
)
async def analyze_text(request: TextAnalysisRequest):
    check_session_id(request.session_id)

    # Text mode has only the text model. If it is not loaded, refuse with a
    # 503 instead of returning (and forwarding) a fake neutral reading.
    if not registry.is_available("roberta"):
        raise text_model_unavailable()

    try:
        def _run():
            text_state = process_text_emotion(request.text)
            # Forwarding to the LLM happens inside this call now, for every
            # mode, so there is no separate forward step here any more.
            return process_and_print_unified_json(
                text_state=text_state,
                voice_state=None,
                face_state=None,
                raw_text=request.text,
                # Text mode has no voice and no face. They are reported as
                # unavailable, never as a neutral reading.
                voice_emo_raw=UNAVAILABLE,
                face_emo_raw=UNAVAILABLE,
                session_id=request.session_id,
                request_id=request.request_id,
            )

        payload = await asyncio.to_thread(_run)
        return payload

    except HTTPException:
        raise
    except Exception as exc:
        raise server_error("Text", exc) from exc
