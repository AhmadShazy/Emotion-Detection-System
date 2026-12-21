"""
scripts/download_bakeoff_models.py
==================================
Downloads the experimental bake-off models (about 2.1 GB). Only needed when
FACE_MODEL, VOICE_MODEL or LIVE_ASR_ENGINE is switched to a new model.

  emotion2vec+ base   huggingface.co/emotion2vec/emotion2vec_plus_base  1.1 GB
  SenseVoice-Small    huggingface.co/FunAudioLLM/SenseVoiceSmall        0.9 GB
  EmotiEffLib B0      github.com/sb-ai-lab/EmotiEffLib                  16 MB

Extra packages: pip install funasr emotiefflib
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # the xet client stalls on some networks

from src.core import bakeoff_models as bm  # noqa: E402

KEEP = ["model.pt", "*.yaml", "*.json", "am.mvn", "*.model", "tokens.txt", "README.md"]


def main():
    from huggingface_hub import snapshot_download
    snapshot_download("emotion2vec/emotion2vec_plus_base", local_dir=bm.E2V_DIR, allow_patterns=KEEP,
                      revision="b318240bfe67db81a8c572ecb37ce9c3759b81c9")
    snapshot_download("FunAudioLLM/SenseVoiceSmall", local_dir=bm.SENSEVOICE_DIR, allow_patterns=KEEP,
                      revision="b89267fa807589e4cdafce084da4ed022326d062")
    bm.load_emotieff()
    print("Bake-off models ready.")


if __name__ == "__main__":
    main()
