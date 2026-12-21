"""
src/ser/ser_engine.py
======================
Speech Emotion Recognition using SpeechBrain Wav2Vec2 IEMOCAP.
Model is owned by ModelRegistry — SEREngine is now a thin wrapper
that gets the classifier from the registry instead of loading it.
"""

import torch
import torchaudio
import soundfile as sf
import numpy as np
import sys
import os

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _apply_patches():
    """
    Prepares the interpreter for SpeechBrain when this module is used
    standalone via the CLI. The registry applies the same patches before it
    loads the model.

    The body used to be a copy of the registry's, and a third partial copy
    lived in scripts/download_models.py. That one omitted the LazyModule patch,
    so the downloader failed on speechbrain 1.1.0 while the server loaded the
    identical model — the copy that was wrong was the one a Docker build
    depends on. There is now one definition, in src/core/speechbrain_compat.py.
    """
    from src.core.speechbrain_compat import apply_patches
    apply_patches()


def _custom_load(filepath, **kwargs):
    """
    Soundfile-based drop-in replacement for torchaudio.load.
    Returns: (Tensor[channels, time], int sample_rate)
    """
    try:
        data, samplerate = sf.read(filepath)
        data = data.astype(np.float32)
        if data.ndim == 1:
            tensor = torch.from_numpy(data).unsqueeze(0)
        else:
            tensor = torch.from_numpy(data.transpose())
        return tensor, samplerate
    except Exception as e:
        print(f"[SEREngine] CRITICAL: _custom_load failed for {filepath}: {e}")
        raise


def clip_to_tail(signal, sample_rate: int, max_seconds: float | None = None):
    """
    Keeps only the last `max_seconds` of a waveform, for the voice-emotion model.

    The ONE place both paths cut audio before SER, so an uploaded file and a
    live turn holding the same speech give the model the same samples. Works
    on numpy arrays and torch tensors, shaped [time] or [channels, time]; the
    cut is always along the last (time) axis.

    max_seconds None reads SER_MAX_SECONDS from src/core/config.py. Zero or
    less means no limit.
    """
    if max_seconds is None:
        from src.core.config import SER_MAX_SECONDS
        max_seconds = SER_MAX_SECONDS
    if max_seconds is None or max_seconds <= 0 or sample_rate <= 0:
        return signal
    limit = int(round(max_seconds * sample_rate))
    if signal.shape[-1] <= limit:
        return signal
    return signal[..., -limit:]


class SEREngine:
    """
    Thin wrapper around the SpeechBrain classifier.
    Gets the model from ModelRegistry — does NOT load it.
    Loading is done once at startup by registry.load_all().
    """

    def __init__(self):
        # Prefer the registry's canonical patch set (already applied at startup).
        # Fall back to the local _apply_patches() only when used standalone via CLI
        # (i.e., when registry is not initialised yet).
        try:
            from src.core.model_registry import registry
            registry._apply_speechbrain_patches()
            self.classifier = registry.get("speechbrain")
        except Exception:
            # CLI / test context — apply patches locally and re-raise if still broken
            _apply_patches()
            from src.core.model_registry import registry
            self.classifier = registry.get("speechbrain")

        print("[SEREngine] Classifier obtained from registry.")

    def predict_emotion(self, audio_file: str, max_seconds: float | None = None) -> tuple:
        """
        Predicts emotion from a WAV file.

        Args:
            audio_file:  Path to a 16kHz mono WAV file.
            max_seconds: Seconds of audio, from the end, the model reads.
                         None uses SER_MAX_SECONDS (the same limit the live
                         call uses); zero or less reads the whole file.

        Returns:
            tuple: (label: str, confidence: float)
                label      — one of "Happy", "Angry", "Neutral", "Sad"
                confidence — real softmax probability from SpeechBrain [0.0, 1.0]
        """
        signal, sample_rate = _custom_load(audio_file)
        signal = clip_to_tail(signal, sample_rate, max_seconds)
        return self.predict_waveform(signal, sample_rate)

    def predict_waveform(self, signal: torch.Tensor, sample_rate: int = 16000) -> tuple:
        """Classify one recording: [time] or [channels, time], at its real rate.

        classify_batch does not resample. Passing stereo directly also treats
        the channels as different recordings and silently selects channel one.
        Both upload and live callers use this normalization and label decoder.
        """
        if sample_rate <= 0 or signal.ndim not in (1, 2) or signal.numel() == 0:
            raise ValueError("SER requires a non-empty waveform and a positive sample rate")
        signal = signal.detach().to(dtype=torch.float32)
        if not torch.isfinite(signal).all():
            raise ValueError("SER waveform contains non-finite samples")
        if signal.ndim == 1:
            signal = signal.unsqueeze(0)
        elif signal.shape[0] > 1:
            signal = signal.mean(dim=0, keepdim=True)
        if sample_rate != 16000:
            signal = torchaudio.functional.resample(signal, sample_rate, 16000)

        # The same steps classify_batch runs (encode -> output MLP -> softmax ->
        # argmax), unrolled so the 768-value embedding is kept: the learned
        # voice+face fusion reads it through the voice head. The label and
        # confidence are unchanged; tests/test_crema_heads.py checks this
        # against classify_batch on a real clip.
        # This checkpoint uses Softmax(apply_log=False): score is a probability,
        # despite the upstream interface docstring describing log probabilities.
        with torch.inference_mode():
            embedding = self.classifier.encode_batch(signal)
            out_prob = self.classifier.hparams.softmax(
                self.classifier.mods.output_mlp(embedding))
            score, index = torch.max(out_prob, dim=-1)
            text_lab = self.classifier.hparams.label_encoder.decode_torch(index)
            # Every class score, not just the winner, so fusion can soft-vote.
            all_probs = out_prob.flatten()
            all_codes = self.classifier.hparams.label_encoder.decode_torch(
                torch.arange(all_probs.numel()))
        self.last_embedding = embedding.flatten().cpu().numpy()

        label_map = {
            "hap": "Happy",
            "ang": "Angry",
            "neu": "Neutral",
            "sad": "Sad",
        }
        self.last_probabilities = {
            label_map.get(code, code): float(score)
            for code, score in zip(all_codes, all_probs.tolist())
        }
        label      = label_map.get(text_lab[0], text_lab[0])
        confidence = float(score[0])   # real softmax probability, not hardcoded

        from src.core import bakeoff_models, crema_heads
        if bakeoff_models.voice_on() and crema_heads.enabled():
            label, confidence = self._bakeoff_reading(signal, label, confidence)

        print(f"[SEREngine] Prediction: {label} (conf={confidence:.3f})")
        return label, confidence


    def _bakeoff_reading(self, signal, label: str, confidence: float) -> tuple:
        """Experimental VOICE_MODEL=sb_e2v: the six-class SpeechBrain + emotion2vec+ head.

        On failure the SpeechBrain reading stays, but without an embedding, so
        fusion uses the rules instead of feeding a head the wrong input.
        """
        from src.core import bakeoff_models, crema_heads
        try:
            vector = bakeoff_models.voice_vector(self.last_embedding, signal.cpu().numpy())
            reading = crema_heads.predict_voice(vector)
        except Exception as exc:
            print(f"[SEREngine] emotion2vec+ reading failed, keeping SpeechBrain: {exc}")
            self.last_embedding = None
            return label, confidence
        self.last_embedding = vector
        self.last_probabilities = {name.capitalize(): score
                                   for name, score in reading["probabilities"].items()}
        return reading["emotion"].capitalize(), reading["confidence"]


# ── CLI test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if os.path.exists("input.wav"):
        engine           = SEREngine()
        emotion, conf    = engine.predict_emotion("input.wav")
        print(f"Predicted Emotion: {emotion} (confidence: {conf:.3f})")
    else:
        print("No input.wav found. Place a WAV file named input.wav and re-run.")
