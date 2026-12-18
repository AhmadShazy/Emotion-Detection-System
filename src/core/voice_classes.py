"""
src/core/voice_classes.py
=========================
How the voice-only reading gets more than four emotions (flaw #7, FYP 2
Phase 3).

The problem
-----------
The voice label comes from SpeechBrain's IEMOCAP model, which knows four
emotions: happy, angry, neutral and sad. A frightened or disgusted voice can
only come out as one of those four. The CREMA-D voice head
(src/core/crema_heads.py) reads the SAME wav2vec2 embedding and knows six
(angry, disgust, fear, happy, neutral, sad), but it failed the sadness rule on
the locked test (docs/FINAL_TEST_RESULTS.md), so until now it was used only
inside the learned voice+face head.

The two ways of combining them
------------------------------
    blend   w * SpeechBrain + (1 - w) * head
            Both models vote on every class. Fear and disgust come only from
            the head, so their share is at most (1 - w).

    graft   SpeechBrain keeps its own four-way split. The head's fear and
            disgust mass, times k (capped at GRAFT_CAP), is added on top, and
            SpeechBrain's four scores share what is left:
                fear    = min(cap, k * (head_fear + head_disgust)) * head_fear share
                angry.. = SpeechBrain's score * (1 - that extra mass)
            So the head only decides HOW MUCH of the clip is fear or disgust;
            which of happy/angry/neutral/sad the rest is stays SpeechBrain's
            call, which keeps SpeechBrain's sadness recall.

Which one is served, and with what number, is set in src/core/config.py
(VOICE_CLASSES, VOICE_CLASS_WEIGHT), and was chosen on held-out CREMA-D
validation actors by scripts/measure_voice_classes.py. "speechbrain" keeps the
old four-class reading exactly.

The output uses SpeechBrain's capitalised label style ("Angry", "Fear"), so the
rest of the pipeline, logs and tone rules see the same kind of label as before.
"""

# The most of a clip the graft can hand to fear + disgust. Leaves SpeechBrain
# at least a tenth, so its ordering of the other four still counts.
GRAFT_CAP = 0.9

MODES = ("speechbrain", "blend", "graft")

# Head labels -> the label style SpeechBrain's readings use in this code base.
_STYLE = {
    "angry": "Angry", "disgust": "Disgust", "fear": "Fear",
    "happy": "Happy", "neutral": "Neutral", "sad": "Sad",
}


def _norm(scores: dict) -> dict:
    """Lower-case keys, numbers only, negatives dropped."""
    out = {}
    for label, value in (scores or {}).items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if value > 0.0:
            key = str(label).lower().strip()
            out[key] = out.get(key, 0.0) + value
    return out


def blend(speechbrain: dict, head: dict, weight: float) -> dict:
    """w * SpeechBrain + (1 - w) * head, over the union of their labels."""
    sb, hd = _norm(speechbrain), _norm(head)
    weight = min(1.0, max(0.0, float(weight)))
    return {label: weight * sb.get(label, 0.0) + (1.0 - weight) * hd.get(label, 0.0)
            for label in set(sb) | set(hd)}


def graft(speechbrain: dict, head: dict, factor: float) -> dict:
    """SpeechBrain's four-way split plus the head's fear and disgust mass."""
    sb, hd = _norm(speechbrain), _norm(head)
    fear, disgust = hd.get("fear", 0.0), hd.get("disgust", 0.0)
    extra = min(GRAFT_CAP, max(0.0, float(factor)) * (fear + disgust))
    sb_total = sum(sb.values())
    out = {label: (1.0 - extra) * value / sb_total for label, value in sb.items()} \
        if sb_total > 0 else {}
    if fear + disgust > 0:
        out["fear"] = out.get("fear", 0.0) + extra * fear / (fear + disgust)
        out["disgust"] = out.get("disgust", 0.0) + extra * disgust / (fear + disgust)
    return out


def combine(speechbrain: dict, head: dict, mode: str, weight: float) -> dict | None:
    """
    The served voice distribution, in SpeechBrain's label style, or None when
    the mode is "speechbrain" (or unknown) or either input is missing, so the
    caller keeps the four-class reading unchanged.
    """
    if mode not in ("blend", "graft") or not speechbrain or not head:
        return None
    merged = blend(speechbrain, head, weight) if mode == "blend" \
        else graft(speechbrain, head, weight)
    merged = {label: value for label, value in merged.items() if value > 0.0}
    total = sum(merged.values())
    if total <= 0.0:
        return None
    return {_STYLE.get(label, label.capitalize()): value / total
            for label, value in merged.items()}
