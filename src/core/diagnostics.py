"""
src/core/diagnostics.py
=======================
Opt-in per-turn accuracy log (DIAG_LOG=true).

One JSON line per analysed turn or upload, written to
data/diagnostics/turns.jsonl, so a wrong label on real microphone and webcam
input can be traced to the modality that produced it: text, the SpeechBrain
voice label, the voice head, the face rules, the face head or the learned
voice+face fusion. It also keeps the 104 face blendshape statistics the face
head read, so a labelled self-recording session can be re-scored offline.

Nothing here changes a result. A logging failure is printed and ignored.
"""

import datetime
import json
import os
import threading

from src.core.config import DIAG_LOG

DIAG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "diagnostics", "turns.jsonl",
)
_lock = threading.Lock()


def enabled() -> bool:
    return DIAG_LOG


def _rounded(values, digits=3):
    if values is None:
        return None
    if isinstance(values, dict):
        return {k: round(float(v), digits) for k, v in values.items()}
    return [round(float(v), digits) for v in values]


def build_record(raw_text, text_state, voice_state, face_state, fusion) -> dict:
    """The per-modality readings of one turn, as plain JSON values."""
    from src.core import crema_heads

    record = {
        "time": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "transcript": raw_text or "",
        "text": None, "voice": None, "face": None, "av_head": None,
        "final": {
            "emotion": fusion.get("dominant_emotion"),
            "confidence": fusion.get("confidence"),
            "av_fusion": fusion.get("av_fusion"),
            "probabilities": fusion.get("emotion_probabilities"),
            "contributions": fusion.get("modality_contributions"),
            # This turn alone, before smoothing across the session's turns,
            # and whether a clear new emotion restarted the smoothing.
            "turn_family_scores": fusion.get("turn_family_scores"),
            "smoothing_restarted": fusion.get("smoothing_restarted"),
        },
    }
    if text_state:
        record["text"] = {"emotion": text_state.get("emotion"),
                          "confidence": round(float(text_state.get("confidence", 0)), 3),
                          "reliability": text_state.get("reliability")}
    voice_raw = None
    if voice_state:
        voice_raw = voice_state.get("head_raw_probabilities")
        record["voice"] = {"emotion": voice_state.get("emotion"),
                           "confidence": voice_state.get("confidence"),
                           "reliability": voice_state.get("reliability"),
                           "head_raw": _rounded(voice_raw)}
    face_raw = None
    if face_state:
        face_raw = face_state.get("head_raw_probabilities")
        record["face"] = {"emotion": face_state.get("emotion"),
                          "confidence": round(float(face_state.get("confidence", 0)), 3),
                          "rule_emotion": face_state.get("rule_emotion"),
                          "coverage": round(float(face_state.get("reliability", 0)), 3),
                          "frames_with_face": face_state.get("diag_frames_with_face"),
                          "head_probabilities": _rounded(face_state.get("head_probabilities")),
                          "head_raw": _rounded(face_raw),
                          "features": _rounded(face_state.get("diag_features"), 4)}
    if voice_raw is not None and face_raw is not None:
        try:
            served = crema_heads.predict_av(voice_raw, face_raw, crema_heads.TRAINED_FACE_COVERAGE)
            at_coverage = crema_heads.predict_av(voice_raw, face_raw, face_state.get("reliability", 1.0))
            record["av_head"] = {"emotion": served["emotion"],
                                 "probabilities": _rounded(served["probabilities"]),
                                 "emotion_if_fed_live_coverage": at_coverage["emotion"]}
        except Exception as exc:  # diagnostics must never break a request
            record["av_head"] = {"error": str(exc)}
    return record


def log_turn(raw_text, text_state, voice_state, face_state, fusion) -> None:
    if not DIAG_LOG:
        return
    try:
        record = build_record(raw_text, text_state, voice_state, face_state, fusion)
        os.makedirs(os.path.dirname(DIAG_PATH), exist_ok=True)
        with _lock, open(DIAG_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        face = record["face"] or {}
        voice = record["voice"] or {}
        print(f"[Diag] text={(record['text'] or {}).get('emotion')} "
              f"voice={voice.get('emotion')} face={face.get('emotion')} "
              f"(rules {face.get('rule_emotion')}, coverage {face.get('coverage')}) "
              f"av={(record['av_head'] or {}).get('emotion')} -> {record['final']['emotion']}")
    except Exception as exc:
        print(f"[Diag] Could not write diagnostics: {exc}")
