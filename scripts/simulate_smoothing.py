"""
scripts/simulate_smoothing.py
=============================
Shows how the per-session emotion smoothing (FYP 2 Phase 3, flaw #8) trades
label stability against reaction speed, on SYNTHETIC sessions.

Why synthetic: there is no labelled multi-turn conversation data in this
project. The locked accuracy sets (GoEmotions text, CREMA-D face and fusion)
are single clips, scored with a fresh EmotionStateManager per clip, so they
only ever see the first turn of a session, which smoothing never changes.
This script is therefore a sanity check for choosing EMOTION_SMOOTHING_ALPHA
and EMOTION_SWITCH_SCORE, not an accuracy measurement.

Each session has a "true" emotion that holds for 4-10 turns and then changes.
Every turn gives that emotion 0.35-0.60 of the score plus random noise on all
five emotions. Two numbers are reported per setting:
  - label changes per real change: 1.00 means the label only moves when the
    emotion really changes; 2.00 means one extra, noisy flip per real change.
  - agreement: share of turns whose label equals the true emotion (it also
    drops when the label reacts late to a real change).

Usage:
    python scripts/simulate_smoothing.py
    python scripts/simulate_smoothing.py --sessions 500 --noise 0.6 0.8
"""

import argparse
import contextlib
import io
import os
import random
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.core.emotion_labels import FAMILY                     # noqa: E402
from src.streaming.emotion_state_manager import EmotionStateManager  # noqa: E402

# Family -> one go_emotions label the text model would emit for it.
MODEL_LABEL = {"sad": "sadness", "neutral": "neutral", "angry": "anger",
               "happy": "joy", "fear": "fear"}
FAMILIES = list(MODEL_LABEL)

# (alpha, switch score). alpha 1.0 = no smoothing (the old per-turn label).
SETTINGS = [(1.0, 1.0), (0.7, 0.5), (0.6, 0.5), (0.5, 0.5)]


def make_turn(true_family, rng, noise):
    """One text state: the true emotion leads, every emotion gets noise."""
    scores = {MODEL_LABEL[f]: rng.random() * noise for f in FAMILIES}
    scores[MODEL_LABEL[true_family]] += 0.35 + rng.random() * 0.25
    total = sum(scores.values())
    if total > 0.95:
        scores = {k: v * 0.95 / total for k, v in scores.items()}
    top = max(scores.items(), key=lambda x: x[1])
    return {"emotion": top[0], "confidence": top[1], "reliability": 1.0,
            "probabilities": scores}


def make_truth(rng, turns):
    """True emotion per turn: runs of 4-10 turns, each a different emotion."""
    truth, current = [], rng.choice(FAMILIES)
    while len(truth) < turns:
        truth += [current] * rng.randint(4, 10)
        current = rng.choice([f for f in FAMILIES if f != current])
    return truth[:turns]


def evaluate(alpha, switch, sessions, noise, turns=30):
    label_changes = real_changes = agree = total = 0
    for seed in range(sessions):
        rng = random.Random(seed)
        truth = make_truth(rng, turns)
        states = [make_turn(t, rng, noise) for t in truth]
        manager = EmotionStateManager(smoothing_alpha=alpha, switch_score=switch,
                                      confidence_weight=0.7)
        with contextlib.redirect_stdout(io.StringIO()):   # fuse() prints a line
            labels = [FAMILY[manager.fuse(s, None, None)["dominant_emotion"]]
                      for s in states]
        label_changes += sum(a != b for a, b in zip(labels, labels[1:]))
        real_changes += sum(a != b for a, b in zip(truth, truth[1:]))
        agree += sum(a == b for a, b in zip(labels, truth))
        total += len(labels)
    return label_changes / real_changes, agree / total


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sessions", type=int, default=300)
    parser.add_argument("--noise", type=float, nargs="+",
                        default=[0.4, 0.6, 0.8, 1.0])
    args = parser.parse_args()

    print(f"{args.sessions} synthetic sessions of 30 turns per noise level\n")
    print(f"{'noise':>5}  {'alpha':>5}  {'switch':>6}  "
          f"{'changes/real':>12}  {'agreement':>9}")
    for noise in args.noise:
        for alpha, switch in SETTINGS:
            ratio, agreement = evaluate(alpha, switch, args.sessions, noise)
            print(f"{noise:>5.1f}  {alpha:>5.1f}  {switch:>6.2f}  "
                  f"{ratio:>12.2f}  {agreement:>9.3f}")
        print()


if __name__ == "__main__":
    main()
