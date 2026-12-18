"""
tests/test_live_upload_alignment.py
===================================
Flaw #10 / #18: the live call and the upload routes must read the same input
the same way, and every setting where they still differ must come from
src/core/config.py, not from a constant hidden in one module.

No model is loaded here: the voice model, ASR and face reader are replaced by
small fakes, so these run in the cloud as well as on the laptop.
"""

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── 1. One home for every setting ─────────────────────────────────────────────

def test_mode_settings_live_in_config():
    from src.core import config
    assert isinstance(config.UPLOAD_VIDEO_FPS, int) and config.UPLOAD_VIDEO_FPS >= 1
    assert isinstance(config.LIVE_VIDEO_FPS, int) and config.LIVE_VIDEO_FPS >= 1
    assert isinstance(config.SER_MAX_SECONDS, float)
    assert isinstance(config.LIVE_ASR_MODEL, str) and config.LIVE_ASR_MODEL
    assert isinstance(config.UPLOAD_ASR_MODEL, str) and config.UPLOAD_ASR_MODEL


def test_old_names_now_point_at_config():
    from src.core import config
    from src.video import ingest
    from src.streaming import call_session
    assert ingest.FRAME_SAMPLE_FPS == config.UPLOAD_VIDEO_FPS
    assert call_session.SER_MAX_SECONDS == config.SER_MAX_SECONDS
    # The live frame buffer follows the live rate instead of a fixed 90.
    assert call_session.MAX_VIDEO_FRAMES == (
        call_session.VIDEO_BUFFER_SECONDS * config.LIVE_VIDEO_FPS)


@pytest.mark.parametrize("name", [
    "FRAME_SAMPLE_FPS", "UPLOAD_VIDEO_FPS", "LIVE_VIDEO_FPS",
    "SER_MAX_SECONDS", "LIVE_ASR_MODEL", "UPLOAD_ASR_MODEL",
])
def test_no_module_hard_codes_a_mode_setting(name):
    """Outside config.py, none of these names may be set to a literal value."""
    offenders = []
    for path in list((PROJECT_ROOT / "src").rglob("*.py")) + list(
            (PROJECT_ROOT / "routers").glob("*.py")):
        if path.name == "config.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == name:
                        offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}")
    assert not offenders, f"{name} hard-coded in {offenders}"


def test_asr_model_sizes_come_from_config(monkeypatch):
    """The registry loads whatever size config names, for both paths."""
    from src.core import config
    from src.core.model_registry import ModelRegistry

    calls = {}
    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = lambda size, **kw: calls.setdefault("live", size)
    fake_whisper = types.ModuleType("whisper")
    fake_whisper.load_model = lambda size, **kw: calls.setdefault("upload", size)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    monkeypatch.setattr(config, "LIVE_ASR_MODEL", "small-live")
    monkeypatch.setattr(config, "UPLOAD_ASR_MODEL", "big-upload")

    registry = ModelRegistry.__new__(ModelRegistry)
    registry._models = {}
    registry._load_faster_whisper()
    registry._load_whisper()
    assert calls == {"live": "small-live", "upload": "big-upload"}


def test_upload_timeline_uses_upload_rate(monkeypatch):
    from src.core import config
    from src.faceexpression.mediapipe_analyzer import _timeline
    monkeypatch.setattr(config, "UPLOAD_VIDEO_FPS", 2)
    assert _timeline(["a", "a", "b"]) == "0.00s - 1.00s : a\n1.00s - 1.50s : b"


# ── 2. The shared SER window ──────────────────────────────────────────────────

def test_clip_to_tail_keeps_the_end():
    from src.ser.ser_engine import clip_to_tail
    audio = np.arange(10 * 16000, dtype=np.float32)
    clip = clip_to_tail(audio, 16000, 6.0)
    assert len(clip) == 6 * 16000
    assert clip[-1] == audio[-1] and clip[0] == audio[4 * 16000]


def test_clip_to_tail_handles_tensors_short_clips_and_no_limit():
    from src.ser.ser_engine import clip_to_tail
    stereo = torch.zeros(2, 10 * 16000)
    assert clip_to_tail(stereo, 16000, 6.0).shape == (2, 6 * 16000)
    short = np.zeros(3 * 16000, dtype=np.float32)
    assert clip_to_tail(short, 16000, 6.0) is short
    assert clip_to_tail(stereo, 16000, 0).shape == (2, 10 * 16000)


def test_clip_to_tail_default_reads_config(monkeypatch):
    from src.core import config
    from src.ser.ser_engine import clip_to_tail
    monkeypatch.setattr(config, "SER_MAX_SECONDS", 2.0)
    assert len(clip_to_tail(np.zeros(5 * 16000), 16000)) == 2 * 16000


# ── 3. Same recording, both paths, same voice input ──────────────────────────

def _fake_engine_class(seen: list):
    """A real SEREngine with the SpeechBrain model swapped for a recorder."""
    from src.ser.ser_engine import SEREngine

    class RecordingEngine(SEREngine):
        def __init__(self):
            def encode(signal):
                seen.append(signal.detach().clone())
                return torch.zeros(1, 1, 768)
            self.classifier = SimpleNamespace(
                encode_batch=encode,
                mods=SimpleNamespace(
                    output_mlp=lambda e: torch.tensor([[[0.7, 0.1, 0.1, 0.1]]])),
                hparams=SimpleNamespace(
                    softmax=lambda x: x,
                    label_encoder=SimpleNamespace(
                        decode_torch=lambda index: ["hap", "ang", "neu", "sad"]
                        if index.numel() > 1 else ["hap"])))
    return RecordingEngine


def _speech_like(seconds: float) -> np.ndarray:
    """A loud, varying signal: passes the silence gate, and every sample differs."""
    t = np.arange(int(seconds * 16000), dtype=np.float32) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + t / seconds)).astype(np.float32)


@pytest.mark.parametrize("seconds", [3.0, 10.0])
def test_live_and_upload_give_ser_the_same_samples(tmp_path, monkeypatch, seconds):
    import soundfile as sf
    import src.interactive_modes as modes
    import src.ser.ser_engine as ser_engine
    import src.streaming.unified_pipeline as pipeline
    import src.faceexpression.mediapipe_analyzer as face
    from src.core.model_registry import registry
    from src.streaming.call_session import analyze_turn

    audio = _speech_like(seconds)
    wav = tmp_path / "turn.wav"
    sf.write(wav, audio, 16000, subtype="FLOAT")

    seen = []
    engine = _fake_engine_class(seen)
    monkeypatch.setattr(ser_engine, "SEREngine", engine)   # live imports it here
    monkeypatch.setattr(modes, "SEREngine", engine)        # upload's reference

    # No ASR, no text model, no face model: only the voice input is compared.
    fake_live_asr = SimpleNamespace(transcribe=lambda *a, **k: ([], None))
    fake_upload_asr = SimpleNamespace(transcribe=lambda *a, **k: {"text": ""})
    monkeypatch.setattr(registry, "get", lambda name: {
        "faster_whisper": fake_live_asr, "whisper": fake_upload_asr}[name])
    monkeypatch.setattr(face, "analyze_jpeg_frames", lambda frames: None)
    monkeypatch.setattr(pipeline, "process_and_print_unified_json",
                        lambda **kwargs: kwargs)

    live = analyze_turn(audio, [], session_id=None)
    _text, upload_voice, _stt, upload_label = modes.process_voice_pipeline(str(wav))

    assert len(seen) == 2, "each path should call the voice model once"
    live_input, upload_input = seen
    from src.core.config import SER_MAX_SECONDS
    expected = int(min(seconds, SER_MAX_SECONDS) * 16000)
    assert live_input.shape[-1] == upload_input.shape[-1] == expected
    assert torch.allclose(live_input, upload_input, atol=1e-6)
    assert live["voice_emo_raw"] == upload_label == "Happy"


def test_live_face_rate_matches_upload_by_default(monkeypatch):
    """Chosen 2026-12-17: live samples faces at the same rate as uploads."""
    import importlib
    from src.core import config
    monkeypatch.delenv("LIVE_VIDEO_FPS", raising=False)
    monkeypatch.delenv("UPLOAD_VIDEO_FPS", raising=False)
    fresh = importlib.reload(config)
    try:
        assert fresh.LIVE_VIDEO_FPS == fresh.UPLOAD_VIDEO_FPS == 5
    finally:
        importlib.reload(config)
