"""
tests/test_upload_hygiene.py
============================
FYP 2 Phase 4, flaws #13 and #15: privacy and safe errors on the upload routes.

What is guarded here:
  1. /analyze/voice leaves NO audio on disk, including when the upload had to
     be converted to 16 kHz mono (two files: original + converted copy).
  2. An unreadable audio upload is a 400 (the user's file), not a 500.
  3. A crash inside any route returns a fixed message with a reference id,
     never the raw exception text (which can hold server paths).

The models are never loaded: the heavy pipeline functions are replaced with
small fakes, so these tests run in seconds on any machine.

Run:  python -m pytest tests/test_upload_hygiene.py -v
"""

import glob
import io
import json
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.testclient import TestClient

import routers.voice as voice_router
import routers.text as text_router


SECRET = "/very/secret/server/path/model.bin"

with open(sorted(glob.glob(
        os.path.join(PROJECT_ROOT, "contract", "payloads", "*.json")))[0],
        encoding="utf-8") as _fh:
    EXAMPLE_PAYLOAD = json.load(_fh)


def _wav_bytes(sample_rate: int, channels: int, seconds: float = 1.5) -> bytes:
    """A short sine tone as WAV bytes, at any rate and channel count."""
    import soundfile as sf

    t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    tone = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    data = np.stack([tone] * channels, axis=1) if channels > 1 else tone
    buf = io.BytesIO()
    sf.write(buf, data, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture
def voice_client(tmp_path, monkeypatch):
    """The voice router alone, writing into a temp folder, with fake models."""
    monkeypatch.setattr(voice_router, "_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(voice_router, "_check_audio_has_speech", lambda path: True)

    seen_paths = []

    def fake_pipeline(path, speech_checked=False):
        seen_paths.append(path)
        # The file handed to the models must exist while they run.
        assert os.path.isfile(path)
        return None, None, "hello there", "neutral"

    monkeypatch.setattr(voice_router, "process_voice_pipeline", fake_pipeline)
    # A real frozen contract payload, so the route's response model accepts it.
    monkeypatch.setattr(
        voice_router, "process_and_print_unified_json",
        lambda **kwargs: dict(EXAMPLE_PAYLOAD),
    )
    app = FastAPI()
    app.include_router(voice_router.router, prefix="/analyze")
    return TestClient(app), tmp_path, seen_paths


def _post_voice(client, payload: bytes):
    return client.post(
        "/analyze/voice",
        files={"file": ("clip.wav", payload, "audio/wav")},
    )


def test_voice_upload_already_16k_leaves_no_file(voice_client):
    client, folder, seen = voice_client
    response = _post_voice(client, _wav_bytes(16000, 1))
    assert response.status_code == 200, response.text
    assert len(seen) == 1
    assert os.listdir(folder) == []


def _ffmpeg_available() -> bool:
    import shutil
    return shutil.which("ffmpeg") is not None


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg not installed")
def test_converted_voice_upload_leaves_no_file(voice_client):
    """
    The flaw #13 case: 44.1 kHz stereo is converted, so two files exist
    during the request. Both must be gone afterwards.
    """
    client, folder, seen = voice_client
    response = _post_voice(client, _wav_bytes(44100, 2))
    assert response.status_code == 200, response.text
    # The models saw the converted copy, not the original.
    assert seen and seen[0].endswith("_16k.wav")
    assert os.listdir(folder) == [], f"left on disk: {os.listdir(folder)}"


def test_voice_failure_still_deletes_the_upload(voice_client, monkeypatch):
    client, folder, _ = voice_client

    def boom(path, speech_checked=False):
        raise RuntimeError(f"model exploded reading {SECRET}")

    monkeypatch.setattr(voice_router, "process_voice_pipeline", boom)
    response = _post_voice(client, _wav_bytes(16000, 1))
    assert response.status_code == 500
    assert os.listdir(folder) == []


def test_unreadable_audio_is_400_without_paths(voice_client):
    client, folder, _ = voice_client
    junk = b"RIFF" + os.urandom(20000)  # long enough, but not a real WAV
    response = _post_voice(client, junk)
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert str(folder) not in detail
    assert "api_voice_" not in detail
    assert os.listdir(folder) == []


def test_voice_crash_hides_exception_text(voice_client, monkeypatch):
    client, _, _ = voice_client

    def boom(path, speech_checked=False):
        raise RuntimeError(f"secret detail {SECRET}")

    monkeypatch.setattr(voice_router, "process_voice_pipeline", boom)
    response = _post_voice(client, _wav_bytes(16000, 1))
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert SECRET not in detail
    assert "secret detail" not in detail
    assert "Reference:" in detail


def test_text_crash_hides_exception_text(monkeypatch):
    def boom(text):
        raise RuntimeError(f"secret detail {SECRET}")

    monkeypatch.setattr(text_router, "process_text_emotion", boom)
    # The text model counts as loaded, so the route reaches the crash.
    monkeypatch.setattr(text_router.registry, "is_available", lambda name: True)
    app = FastAPI()
    app.include_router(text_router.router, prefix="/analyze")
    client = TestClient(app)

    response = client.post("/analyze/text", json={"text": "I am fine"})
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert SECRET not in detail
    assert "Reference:" in detail


def test_server_error_helper_shape():
    from routers.errors import server_error

    err = server_error("Video", ValueError(SECRET))
    assert err.status_code == 500
    assert SECRET not in err.detail
    assert err.detail.startswith("Video analysis failed on the server.")


def test_voice_route_runs_the_silence_check_once(voice_client, monkeypatch):
    """
    Flaw #17: the route checks for speech (to answer 422) and used to let the
    pipeline run the same RMS check again on the same file. The route now
    tells the pipeline the check is done.
    """
    client, _, _ = voice_client
    calls = []
    monkeypatch.setattr(
        voice_router, "_check_audio_has_speech",
        lambda path: calls.append(path) or True,
    )
    flags = []

    def fake_pipeline(path, speech_checked=False):
        flags.append(speech_checked)
        return None, None, "hello there", "neutral"

    monkeypatch.setattr(voice_router, "process_voice_pipeline", fake_pipeline)
    response = _post_voice(client, _wav_bytes(16000, 1))
    assert response.status_code == 200, response.text
    assert len(calls) == 1
    assert flags == [True]


def test_uploads_use_the_upload_beam_size(tmp_path, monkeypatch):
    """
    Flaw #16: uploads decode with UPLOAD_ASR_BEAM_SIZE (default 1), separate
    from the live call's ASR_BEAM_SIZE.
    """
    from types import SimpleNamespace
    import src.interactive_modes as modes
    from src.core import config
    from src.core.model_registry import registry

    wav = tmp_path / "clip.wav"
    wav.write_bytes(_wav_bytes(16000, 1))

    calls = []

    def transcribe(path, **kwargs):
        calls.append(kwargs)
        return {"text": "hello there"}

    monkeypatch.setattr(registry, "get", lambda name: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(modes, "SEREngine", lambda: SimpleNamespace(
        predict_emotion=lambda path: ("neu", 0.5)))
    monkeypatch.setattr(modes, "analyze_text_emotion", lambda *a, **k: [])

    modes.process_voice_pipeline(str(wav), speech_checked=True)
    assert calls and calls[0]["beam_size"] == config.UPLOAD_ASR_BEAM_SIZE
    assert config.UPLOAD_ASR_BEAM_SIZE == 1
