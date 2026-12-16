"""Regression checks for inference mistakes, not estimates of model accuracy."""

import sys
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.faceexpression.mediapipe_analyzer import classify_frame, _smooth
from src.streaming.emotion_state_manager import EmotionStateManager
from src.streaming.llm_adapter import LLMAdapter
from src.streaming.unified_pipeline import build_text_state


@pytest.mark.parametrize("label", ["surprise", "curiosity", "confusion", "realization"])
def test_goemotions_surprise_family_uses_official_mapping(label):
    state = {"emotion": label, "confidence": 0.9, "reliability": 1.0}
    assert EmotionStateManager().fuse(state, None, None)["dominant_emotion"] == "surprised"


def test_missing_text_prediction_cannot_dilute_voice():
    text = build_text_state("valid speech but failed text inference", [])
    voice = {"emotion": "Sad", "confidence": 0.8, "reliability": 0.95}
    alone = EmotionStateManager().fuse(None, voice, None)
    combined = EmotionStateManager().fuse(text, voice, None)
    assert text is None
    assert combined["confidence"] == alone["confidence"]


def test_missing_turns_do_not_build_neutral_confidence():
    manager = EmotionStateManager()
    for _ in range(10):
        result = manager.fuse(None, None, None)
        assert result["confidence"] == 0.0
    assert not manager.emotion_memory
    assert max(result["emotion_probabilities"].values()) < 0.2


@pytest.mark.parametrize("field", ["confidence", "reliability"])
def test_zero_evidence_face_does_not_trigger_conflict(field):
    face = {"emotion": "Happy", "confidence": 0.9, "reliability": 1.0}
    face[field] = 0.0
    voice = {"emotion": "Angry", "confidence": 0.8, "reliability": 1.0}
    result = EmotionStateManager().fuse(None, voice, face)
    assert not result["conflict_analysis"]["detected"]
    assert result["confidence"] == EmotionStateManager().fuse(None, voice, None)["confidence"]


def test_weak_prediction_does_not_turn_into_94_percent_probability():
    state = {"emotion": "sad", "confidence": 0.1, "reliability": 1.0}
    result = EmotionStateManager().fuse(state, None, None)
    assert result["emotion_probabilities"]["sad"] < 0.3
    assert sum(result["emotion_probabilities"].values()) == pytest.approx(1.0, abs=0.02)


def test_adapter_keeps_the_winning_emotion_as_the_largest_score():
    fusion = EmotionStateManager().fuse(
        {"emotion": "neutral", "confidence": 0.55, "reliability": 1.0},
        {"emotion": "Angry", "confidence": 0.8, "reliability": 0.9},
        {"emotion": "Happy", "confidence": 0.8, "reliability": 0.9},
    )
    result = LLMAdapter().process(fusion, {"text": "I am frustrated.", "voice_emotion": "Angry"}, {})
    emotion = result["emotion_analysis"]
    assert emotion["emotion_probabilities"][emotion["dominant_emotion"]] == max(emotion["emotion_probabilities"].values())


def test_rounding_preserves_probability_order_across_mixed_signals():
    rng = random.Random(42)
    labels = ["happy", "sad", "angry", "surprised", "neutral", "fear", "disgust"]
    for _ in range(3000):
        states = [{"emotion": rng.choice(labels), "confidence": rng.random(),
                   "reliability": rng.random()} for _ in range(3)]
        fused = EmotionStateManager().fuse(*states)
        output = LLMAdapter().process(fused, {"text": "", "voice_emotion": "neutral"}, {})
        emotion = output["emotion_analysis"]
        probabilities = emotion["emotion_probabilities"]
        assert min(probabilities.values()) >= 0
        assert sum(probabilities.values()) == pytest.approx(1.0)
        assert probabilities[emotion["dominant_emotion"]] == max(probabilities.values())


@pytest.mark.parametrize("text", [
    "The new policy is unacceptable.", "I am so sorry, it was my fault.",
    "I love this!", "This is frustrating.", "I feel fine, okay?",
])
def test_adapter_does_not_guess_labels_from_keywords(text):
    """Since v1.6 the payload label comes from the mapping table only.

    The old adapter re-labelled the fused emotion from transcript keywords
    ("sad" + "sorry" -> guilt). A plain sadness reading must stay "sad" and a
    plain neutral one "neutral", whatever words the text contains.
    """
    for label, expected in (("sadness", "sad"), ("neutral", "neutral"), ("anger", "angry")):
        fused = EmotionStateManager().fuse(
            {"emotion": label, "confidence": 0.8, "reliability": 1.0}, None, None)
        payload = LLMAdapter().process(fused, {"text": text, "voice_emotion": "unavailable"}, {})
        assert payload["emotion_analysis"]["dominant_emotion"] == expected


@pytest.mark.parametrize("scores,expected", [
    ({"jawOpen": 0.8}, "Neutral"),
    ({"cheekSquintLeft": 0.8, "cheekSquintRight": 0.8}, "Neutral"),
    ({"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}, "Happy"),
    ({"jawOpen": 0.8, "browInnerUp": 0.8, "browOuterUpLeft": 0.8}, "Surprised"),
    ({"browDownLeft": 0.8, "eyeSquintLeft": 0.8}, "Angry"),
    ({"mouthFrownLeft": 0.8}, "Sad"),
])
def test_face_rules_need_expression_evidence(scores, expected):
    assert classify_frame(scores) == expected


def test_one_frame_smoothing_window_does_not_keep_previous_frame():
    assert _smooth(["Happy", "Sad", "Angry"], window=1) == ["Happy", "Sad", "Angry"]


@pytest.mark.parametrize("text", ["thanks", "thank you", "bye", "no", "OK", "I"])
def test_real_short_utterances_are_not_blacklisted(text):
    from src.interactive_modes import _is_hallucination
    assert not _is_hallucination(text)


@pytest.mark.parametrize("text", ["", "  ", "...", "…"])
def test_empty_transcripts_are_filtered(text):
    from src.interactive_modes import _is_hallucination
    assert _is_hallucination(text)


def test_silent_upload_skips_both_speech_models(tmp_path, monkeypatch):
    import src.interactive_modes as modes
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
    called = []
    monkeypatch.setattr(modes, "SEREngine", lambda: called.append(True))
    assert modes.process_voice_pipeline(str(path)) == (None, None, "N/A", "N/A")
    assert not called


def test_ser_resamples_and_merges_channels_before_classification(tmp_path):
    from src.ser.ser_engine import SEREngine
    rate = 48000
    tone = 0.1 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack([tone, tone]), rate)
    captured = []

    def encode(signal):
        captured.append(signal)
        return torch.zeros(1, 1, 768)

    # The engine unrolls classify_batch (encode -> output MLP -> softmax ->
    # argmax) so it can keep the embedding for the learned AV fusion.
    engine = SEREngine.__new__(SEREngine)
    engine.classifier = SimpleNamespace(
        encode_batch=encode,
        mods=SimpleNamespace(output_mlp=lambda e: torch.tensor([[[0.8, 0.1, 0.05, 0.05]]])),
        hparams=SimpleNamespace(
            softmax=lambda x: x,
            label_encoder=SimpleNamespace(decode_torch=lambda index: ["hap"])))
    label, confidence = engine.predict_emotion(str(path))
    assert label == "Happy"
    assert confidence == pytest.approx(0.8)
    assert captured[0].shape == (1, 16000)
    assert torch.isfinite(captured[0]).all()
    assert engine.last_embedding.shape == (768,)


def test_long_text_inference_sets_the_token_limit(monkeypatch):
    from src.text_emotion import analysis
    calls = []

    def pipe(text, **kwargs):
        calls.append(kwargs)
        if not kwargs.get("truncation"):
            raise ValueError("input is longer than the positional embeddings")
        return [[{"label": "sadness", "score": 0.9}]]

    monkeypatch.setattr(analysis.registry, "is_available", lambda name: True)
    monkeypatch.setattr(analysis.registry, "get", lambda name: pipe)
    assert analysis.analyze_text_emotion("sad " * 900)[0]["label"] == "sadness"
    assert calls[0]["max_length"] == 512


def test_live_english_decoder_keeps_short_segments_it_accepted(monkeypatch):
    from src.core.model_registry import registry
    from src.core.config import ASR_BEAM_SIZE
    from src.streaming.call_session import analyze_turn
    from src.streaming import unified_pipeline
    from src.faceexpression import mediapipe_analyzer
    from src.text_emotion import analysis
    from src.ser import ser_engine

    calls = []

    def transcribe(audio, **kwargs):
        calls.append(kwargs)
        return iter([SimpleNamespace(text="Thanks", no_speech_prob=0.8, avg_logprob=-0.05)]), None

    monkeypatch.setattr(registry, "get", lambda name: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(ser_engine, "SEREngine", lambda: SimpleNamespace(predict_waveform=lambda *args: ("Happy", 0.8)))
    monkeypatch.setattr(mediapipe_analyzer, "analyze_jpeg_frames", lambda frames: None)
    monkeypatch.setattr(analysis, "analyze_text_emotion", lambda *args, **kwargs: [{"label": "gratitude", "score": 0.9}])
    monkeypatch.setattr(unified_pipeline, "process_and_print_unified_json", lambda **kwargs: kwargs)
    result = analyze_turn(np.ones(16000, dtype=np.float32) * 0.1, [], None)
    assert result["raw_text"] == "Thanks"
    assert result["text_state"]["emotion"] == "gratitude"
    assert calls[0]["language"] == "en"
    assert calls[0]["beam_size"] == ASR_BEAM_SIZE
    assert calls[0]["vad_filter"] is True


def test_benchmark_metrics_do_not_hide_a_never_predicted_class():
    from scripts.evaluate_text_emotion import classification_metrics
    report = classification_metrics(["sad", "sad", "surprised"], ["sad", "happy", "happy"])
    assert report["accuracy"] == pytest.approx(1 / 3)
    assert report["per_class"]["sad"]["f1"] == pytest.approx(2 / 3)
    assert report["per_class"]["surprised"]["recall"] == 0
    assert report["confusion_matrix"]["surprised"]["happy"] == 1
