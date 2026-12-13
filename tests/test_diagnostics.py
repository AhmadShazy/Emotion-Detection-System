import json

from src.core import diagnostics
from src.streaming.emotion_state_manager import EmotionStateManager

VOICE_RAW = [0.05, 0.05, 0.10, 0.05, 0.45, 0.30]
FACE_RAW = [0.05, 0.10, 0.10, 0.05, 0.25, 0.45]


def _states():
    text = {"emotion": "sadness", "confidence": 0.8, "reliability": 1.0}
    voice = {"source": "voice", "emotion": "Neutral", "confidence": 0.99, "reliability": 1.0,
             "head_raw_probabilities": VOICE_RAW}
    face = {"source": "face", "emotion": "Sad", "confidence": 0.5, "reliability": 0.9,
            "instability": 0.1, "rule_emotion": "Neutral", "head_raw_probabilities": FACE_RAW}
    return text, voice, face


def test_record_names_every_modality_and_the_av_reading():
    text, voice, face = _states()
    fusion = EmotionStateManager().fuse(text, voice, face)
    record = diagnostics.build_record("I feel low today", text, voice, face, fusion)
    json.dumps(record)  # plain JSON values only
    assert record["text"]["emotion"] == "sadness"
    assert record["voice"]["emotion"] == "Neutral"
    assert record["face"]["rule_emotion"] == "Neutral"
    assert record["face"]["coverage"] == 0.9
    assert record["av_head"]["emotion"] == "sad"
    assert record["av_head"]["emotion_if_fed_live_coverage"] == "neutral"
    assert record["final"]["emotion"] == fusion["dominant_emotion"]


def test_log_turn_is_off_by_default_and_writes_jsonl_when_on(tmp_path, monkeypatch):
    text, voice, face = _states()
    fusion = EmotionStateManager().fuse(text, voice, face)
    path = tmp_path / "diag" / "turns.jsonl"
    monkeypatch.setattr(diagnostics, "DIAG_PATH", str(path))
    monkeypatch.setattr(diagnostics, "DIAG_LOG", False)
    diagnostics.log_turn("hi", text, voice, face, fusion)
    assert not path.exists()
    monkeypatch.setattr(diagnostics, "DIAG_LOG", True)
    diagnostics.log_turn("hi", text, voice, face, fusion)
    diagnostics.log_turn("hi", None, None, None, EmotionStateManager().fuse(None, None, None))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["face"] is None
