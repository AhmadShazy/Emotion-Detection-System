"""
src/core/emotion_labels.py
==========================
The ONE label space the whole input module uses, and the fixed table that
maps every model's own labels into it.

Why this file exists
--------------------
Before this file, a text reading made a lossy round trip:

    RoBERTa's 28 go_emotions labels
      -> collapsed to 7 core labels      (EmotionStateManager._align_emotion)
      -> guessed back out to 15 labels   (LLMAdapter.map_emotion, keyword rules)

"remorse" became "sad" and then became "guilt" again only if the transcript
happened to contain "sorry", "regret" or "my fault". "I regret it" kept the
word, but "I wish I hadn't done that" stayed plain "sad". Nervousness became
"fear" and only came back as "anxiety" on a keyword. Confusion and curiosity
became "surprised" and then got a cheerful tone.

Now every model label is mapped ONCE, by the table below, straight to the
label the LLM receives. Nothing is guessed from keywords.

Two levels
----------
Every payload label belongs to exactly one FAMILY. The seven families are the
Ekman groups that Google's GoEmotions paper publishes for its 28 labels
(joy, sadness, anger, fear, surprise, disgust, plus neutral), named the way the
rest of this code names them:

    family      payload labels in it
    ---------   -----------------------------
    happy       happy, joy
    sad         sad, guilt, shame
    angry       angry, frustration
    fear        fear, anxiety
    surprised   surprised
    disgust     disgust
    neutral     neutral, calm, concerned

Fusion first picks the FAMILY with the most combined score (all of its labels
added up), then the strongest label INSIDE that family. Deciding the family
first keeps the decision exactly as robust as before: "remorse 0.3 +
sadness 0.3" still counts as 0.6 for the sad family, so splitting sad into
three labels cannot make a sad message lose to a weaker happy one.

Because every go_emotions label stays in the same family it was collapsed to
before, the family decision (and so the measured 7-class accuracy) is
unchanged by this table; only the label inside the family becomes specific.

calm and concerned
------------------
No current model produces them. go_emotions has no calm label, and its
"caring" and "relief" belong to the joy family in Google's Ekman mapping, so
they map to "happy" here to keep the family decision unchanged. Both keys stay
in the payload because the LLM side parses them, exactly like "empathetic".
Before, they only ever came from keyword guesses ("fine" -> calm,
"hope" -> concerned), which is the guessing this table removes.
"""

# ── Payload labels (the contract's 15 keys, in the LLM side's order) ──────────
PAYLOAD_LABELS = (
    "happy", "sad", "angry", "surprised", "neutral",
    "empathetic", "concerned", "fear", "disgust",
    "shame", "guilt", "anxiety", "frustration",
    "joy", "calm",
)

# `empathetic` is a key the LLM side expects; nothing here measures it.
NEVER_PREDICTED = ("empathetic",)

# Labels that can carry a score (every payload label except empathetic).
SCORED_LABELS = tuple(l for l in PAYLOAD_LABELS if l not in NEVER_PREDICTED)

# ── Families (the seven core labels) ─────────────────────────────────────────
CORE_LABELS = ("happy", "angry", "sad", "surprised", "fear", "disgust", "neutral")

FAMILY = {
    "happy":       "happy",
    "joy":         "happy",
    "sad":         "sad",
    "guilt":       "sad",
    "shame":       "sad",
    "angry":       "angry",
    "frustration": "angry",
    "fear":        "fear",
    "anxiety":     "fear",
    "surprised":   "surprised",
    "disgust":     "disgust",
    "neutral":     "neutral",
    "calm":        "neutral",
    "concerned":   "neutral",
}

# ── The mapping table: any model label -> payload label ───────────────────────
# Keys are lower-case. Every label any model in this repo can emit is listed,
# so an unknown label is a real bug and gets logged (see to_payload_label).
SOURCE_TO_LABEL = {
    # RoBERTa go_emotions (28 labels) ─────────────────────────────────────────
    # joy family
    "joy":            "joy",
    "excitement":     "joy",
    "amusement":      "joy",
    "love":           "joy",
    "admiration":     "happy",
    "approval":       "happy",
    "caring":         "happy",
    "desire":         "happy",
    "gratitude":      "happy",
    "optimism":       "happy",
    "pride":          "happy",
    "relief":         "happy",
    # sadness family
    "sadness":        "sad",
    "grief":          "sad",
    "disappointment": "sad",
    "remorse":        "guilt",
    "embarrassment":  "shame",
    # anger family
    "anger":          "angry",
    "disapproval":    "angry",
    "annoyance":      "frustration",
    # fear family
    "fear":           "fear",
    "nervousness":    "anxiety",
    # surprise family
    "surprise":       "surprised",
    "realization":    "surprised",
    "confusion":      "surprised",
    "curiosity":      "surprised",
    # disgust family
    "disgust":        "disgust",
    # neutral
    "neutral":        "neutral",

    # SpeechBrain IEMOCAP voice model (short codes and full names) ───────────
    "hap": "happy", "ang": "angry", "sad": "sad", "neu": "neutral",
    "happy": "happy", "angry": "angry",

    # Face: MediaPipe rules (Happy, Surprised, Angry, Sad, Neutral) and the
    # CREMA-D heads (angry, disgust, fear, happy, neutral, sad) ───────────────
    "surprised": "surprised",
    "happiness": "happy",

    # Payload labels map to themselves, so hand-built states and older
    # callers that already speak the payload vocabulary keep working.
    "guilt": "guilt", "shame": "shame", "frustration": "frustration",
    "anxiety": "anxiety", "calm": "calm", "concerned": "concerned",
}

# The words the LLM adapter used to say when a modality was absent ("neutral")
# were indistinguishable from a real neutral reading. This is the explicit
# "this modality did not run / gave no usable reading" value.
UNAVAILABLE = "unavailable"

# Internal only, never sent to the LLM side: what the upload pipeline returns
# for a voice label or a transcript when that step produced nothing (silence,
# hallucination filtered, model failed). Routes turn it into UNAVAILABLE (for
# labels) or "" (for text) before the payload is built. One named constant
# replaces the bare "N/A" strings that were compared in five files (flaw #17).
NO_READING = "N/A"


def to_payload_label(source_label) -> str | None:
    """Maps any model's label to its payload label. None for an empty label.

    An unrecognised label is logged and treated as neutral, exactly as the old
    7-label mapping did, so a new model label shows up in the logs instead of
    crashing a request.
    """
    if not source_label:
        return None
    key = str(source_label).lower().strip()
    if not key:
        return None
    label = SOURCE_TO_LABEL.get(key)
    if label is None:
        print(f"[EmotionLabels] ⚠️  Unmapped label: '{key}' → neutral")
        return "neutral"
    return label


def family_of(label) -> str | None:
    """The core family of any label (model label or payload label)."""
    payload = to_payload_label(label)
    return FAMILY.get(payload) if payload else None


def is_available(raw_label) -> bool:
    """True when a raw modality label is a real reading, not a placeholder."""
    if raw_label is None:
        return False
    text = str(raw_label).strip().lower()
    return text not in ("", "n/a", UNAVAILABLE)
