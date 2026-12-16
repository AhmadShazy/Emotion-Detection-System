from collections import deque
from src.core.emotion_scores import round_distribution


class EmotionStateManager:
    def __init__(self, memory_size=5):
        """
        Decision-Level Fusion Engine.
        Fuses multimodal emotion estimates using adaptive weighting,
        temporal memory, and conflict resolution.
        """
        self.base_weights = {
            "voice": 0.4,
            "face":  0.3,
            "text":  0.3,
        }
        # How much a modality's self-reported confidence is worth. This is a
        # TRUST weight, so it belongs on the weight and not on the confidence
        # value — see fuse() for why that distinction decides whether agreement
        # raises confidence or lowers it.
        self.calibration = {
            "voice": 0.9,
            "face":  0.8,
            "text":  1.0,
        }
        self.current_stable_emotion = "neutral"
        self.memory_size            = memory_size

        # Starts EMPTY, not pre-filled with neutrals.
        #
        # Pre-seeding ["neutral"] * 5 gave the neutral class a historical score
        # of 1.0 on the very first turn while every other emotion got 0.0. A
        # first-turn neutral therefore scored 0.97 where a first-turn sadness
        # scored 0.69 — so the system was most confident about the least
        # actionable reading it can produce, and CONTRACT.md's bolded promise
        # that "the first turn of any session cannot exceed 0.70" was false for
        # exactly one emotion. Starting empty makes that promise true for all of
        # them.
        self.emotion_memory = deque(maxlen=memory_size)

    def _align_emotion(self, emotion):
        """
        Maps any emotion label to one of 7 core states:
        happy, angry, sad, fear, surprised, disgust, neutral.

        Covers all 28 RoBERTa go_emotions labels, SpeechBrain
        IEMOCAP 4-class labels, and OpenFace AU classifier labels.

        Previously only covered ~15 labels — causing RoBERTa outputs
        like 'remorse', 'disappointment', 'grief' to fall through
        to 'neutral' incorrectly. Now fully mapped.
        """
        if not emotion:
            return None

        e = str(emotion).lower().strip()

        # ── Happy / Positive ──────────────────────────────────────────────────
        if e in [
            "hap", "happy", "joy", "excitement", "amusement",
            "optimism", "admiration", "approval", "caring",
            "desire", "gratitude", "love", "pride", "relief",
        ]:
            return "happy"

        # ── Angry ─────────────────────────────────────────────────────────────
        if e in [
            "ang", "angry", "anger", "annoyance", "disapproval",
            "frustration",
        ]:
            return "angry"

        # ── Disgust ───────────────────────────────────────────────────────────
        if e in ["disgust"]:
            return "disgust"

        # ── Sad ───────────────────────────────────────────────────────────────
        # Critical fix — remorse/disappointment/grief were previously
        # falling through to neutral causing wrong results like
        # "My car broke down" → happy
        if e in [
            "sad", "sadness", "grief", "disappointment",
            "remorse", "embarrassment",
        ]:
            return "sad"

        # ── Fear / Anxiety ────────────────────────────────────────────────────
        if e in [
            "fear", "nervousness", "anxiety",
        ]:
            return "fear"

        # ── Surprised ─────────────────────────────────────────────────────────
        # Google's GoEmotions -> Ekman mapping groups these four together.
        # Previously surprise was unreachable here because it matched happy.
        if e in ["surprised", "surprise", "realization", "confusion", "curiosity"]:
            return "surprised"

        # ── Neutral ───────────────────────────────────────────────────────────
        if e in ["neu", "neutral", "calm"]:
            return "neutral"

        # Unrecognized — log so we can add it
        print(f"[EmotionStateManager] ⚠️  Unmapped label: '{e}' → neutral")
        return "neutral"

    def _distribution(self, state):
        """
        One modality's reading as {core_label: probability mass}.

        Soft voting. A modality that sends a full score vector under
        "probabilities" (any label vocabulary: RoBERTa's 28 go_emotions labels,
        SpeechBrain's 4 IEMOCAP labels, the face head's 6 classes) has every
        score mapped to its core label and added up, so "remorse 0.3 +
        sadness 0.3" counts as 0.6 sad instead of the second label being
        thrown away. Before this, fuse() kept only each modality's top label as
        a one-hot vote, and the 7-key output was 1-3 real numbers plus a
        uniform residual rather than a distribution.

        The mass is capped at 1.0. RoBERTa go_emotions is multi-label (one
        sigmoid per label), so its scores can sum past 1; they are rescaled
        then. A total under 1.0 is kept as it is: the missing mass is evidence
        this modality did not assign, and the output spreads it as uncertainty.

        A state without "probabilities" (older callers, tests, hand-built
        payloads) falls back to the old one-hot reading
        {top label: confidence}, so its result is unchanged.
        """
        dist = {}
        probabilities = state.get("probabilities")
        if isinstance(probabilities, dict):
            for label, score in probabilities.items():
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    continue
                # Rejects NaN, negatives and zeros in one test.
                if not score > 0.0:
                    continue
                core = self._align_emotion(label)
                if core:
                    dist[core] = dist.get(core, 0.0) + score

        total = sum(dist.values())
        if total <= 0.0:
            return {self._align_emotion(state["emotion"]): float(state["confidence"])}
        if total > 1.0:
            dist = {label: mass / total for label, mass in dist.items()}
        return dist

    def detect_conflict(self, text_state, voice_state, face_state):
        conflict_flag    = False
        conflict_type    = "none"
        conflict_details = ""

        v_emo = self._align_emotion(voice_state["emotion"]) if voice_state else None
        f_emo = self._align_emotion(face_state["emotion"])  if face_state  else None

        if f_emo == "happy" and v_emo == "angry":
            conflict_flag    = True
            conflict_type    = "masked_anger"
            conflict_details = "Face appears happy but voice indicates anger."
        elif f_emo == "neutral" and v_emo == "angry":
            conflict_flag    = True
            conflict_type    = "suppressed_frustration"
            conflict_details = "Face is neutral but voice is angry."
        elif f_emo == "sad" and v_emo == "neutral":
            conflict_flag    = True
            conflict_type    = "internal_sadness"
            conflict_details = "Face shows sadness while voice is neutral."
        elif f_emo == "happy" and v_emo == "sad":
            conflict_flag    = True
            conflict_type    = "masked_sadness"
            conflict_details = "Face appears happy but voice indicates sadness."

        return conflict_flag, conflict_type, conflict_details

    @staticmethod
    def _learned_av(voice_state, face_state):
        """
        The learned voice+face reading, when both modalities carry head scores.

        Promoted after the CREMA-D locked test: 38% -> 66% accuracy on
        voice+face clips against the rule-based combination. Returns None (and
        the rules below are used) when either modality is missing, either head
        did not run, or USE_LEARNED_HEADS=false.
        """
        if not voice_state or not face_state:
            return None
        voice_raw = voice_state.get("head_raw_probabilities")
        face_raw = face_state.get("head_raw_probabilities")
        if voice_raw is None or face_raw is None:
            return None
        from src.core import crema_heads
        if not crema_heads.enabled():
            return None
        try:
            # The head's coverage input is held at the value it was trained on.
            # In the CREMA-D fusion training clips a face was found in every
            # frame of 982 of 984 clips, so the head fitted a steep slope to two
            # outliers: fed a live webcam turn at 0.9 coverage, it pushed sad
            # clips to neutral (validation sad recall 29% -> 6%). Partial
            # coverage is still honoured as the face's fusion WEIGHT below
            # (f_rel), which is what it was meant to express.
            return crema_heads.predict_av(voice_raw, face_raw,
                                          crema_heads.TRAINED_FACE_COVERAGE)
        except Exception as exc:
            print(f"[EmotionStateManager] Learned AV fusion failed, using rules: {exc}")
            return None

    def calculate_dynamics(self):
        emotions = list(self.emotion_memory)
        if not emotions:
            return "stable", 1.0, 0.0

        transitions = sum(
            1 for i in range(1, len(emotions))
            if emotions[i] != emotions[i - 1]
        )
        volatility = transitions / max(1, len(emotions) - 1)
        stability  = 1.0 - volatility

        trend = "stable"
        if len(emotions) >= 3:
            recent = emotions[-2:]
            past   = emotions[:-2]
            if "angry" in recent   and "angry"   not in past:
                trend = "increasing_anger"
            elif "sad" in recent   and "sad"     not in past:
                trend = "increasing_sadness"
            elif "happy" in recent and "happy"   not in past:
                trend = "increasing_happiness"

        return trend, stability, volatility

    def fuse(self, text_state, voice_state, face_state):
        """
        Fuses modalities adaptively and returns a rich result map.

        Each modality votes with its whole probability vector (soft voting,
        see _distribution), weighted by base weight x reliability x
        calibration. The dominant emotion is the argmax of the combined vector.
        """
        # A failed model or unreadable modality is absent evidence. It must
        # neither dilute another signal nor activate conflict reweighting.
        def usable(state):
            if not state or not state.get("emotion"):
                return None
            confidence = state.get("confidence", 0.0)
            reliability = state.get("reliability", 0.0)
            if not (0.0 < confidence <= 1.0 and 0.0 < reliability <= 1.0):
                return None
            return state

        text_state = usable(text_state)
        voice_state = usable(voice_state)
        face_state = usable(face_state)
        scores              = {}
        total_active_weight = 0.0

        t_rel  = text_state["reliability"]  if text_state  else 0.0
        v_rel  = voice_state["reliability"] if voice_state else 0.0
        f_rel  = face_state["reliability"]  if face_state  else 0.0

        conflict_detected, conflict_type, conflict_details = (
            self.detect_conflict(text_state, voice_state, face_state)
        )

        v_weight_mod = 1.0
        f_weight_mod = 1.0

        if conflict_detected:
            if conflict_type in [
                "masked_anger", "suppressed_frustration", "masked_sadness"
            ]:
                v_weight_mod = 1.5
                f_weight_mod = 0.5
            elif conflict_type == "internal_sadness":
                f_weight_mod = 1.5

        modality_contributions = {"voice": 0.0, "face": 0.0, "text": 0.0}

        # Calibration multiplies the WEIGHT, not the confidence.
        #
        # It used to multiply the confidence instead, which put it in the
        # numerator of the ratio below while the denominator kept the
        # uncalibrated weight. Every modality trusted at less than 1.0 — voice
        # at 0.9, face at 0.8 — therefore dragged the final number down just by
        # being present, even when it agreed perfectly. Measured on identical
        # readings at 0.90 confidence: text alone 0.63, text+voice 0.59,
        # text+voice+face 0.57. Adding agreeing evidence made the system less
        # sure, which is backwards, and it pushed the conflict cases — the ones
        # that need all three modalities to exist at all — under the 0.35 mark
        # CONTRACT.md tells the LLM to ignore.
        #
        # With calibration on the weight, each label's score is the
        # weight-averaged probability the modalities gave it:
        #     score[label] = sum(weight_m * p_m[label]) / sum(weight_m)
        # which is weighted soft voting. Reliability is part of the weight and
        # describes signal QUALITY (how much of the clip had a face, how long
        # the text is); the confidence lives only in p_m. Putting confidence
        # in both counted it twice — see build_voice_state.

        def vote(weight, dist):
            """Adds one modality's distribution at the given weight."""
            nonlocal total_active_weight
            for label, mass in dist.items():
                scores[label] = scores.get(label, 0.0) + weight * mass
            total_active_weight += weight
            # How strongly this modality backed its own reading, at its weight.
            return weight * max(dist.values())

        if text_state and text_state["emotion"]:
            weight = (self.base_weights["text"] * t_rel
                      * self.calibration["text"])
            modality_contributions["text"] = vote(
                weight, self._distribution(text_state))

        av_state = self._learned_av(voice_state, face_state)
        if av_state is not None:
            # One voice+face reading replaces the two separate rule votes. It
            # carries the weight the two modalities would have had together,
            # without conflict reweighting: the learned head was trained on
            # exactly these disagreements. The conflict itself is still
            # detected above and reported.
            v_weight = self.base_weights["voice"] * v_rel * self.calibration["voice"]
            f_weight = self.base_weights["face"] * f_rel * self.calibration["face"]
            weight   = v_weight + f_weight
            contrib  = vote(weight, self._distribution(av_state))
            modality_contributions["voice"] = contrib * v_weight / weight
            modality_contributions["face"]  = contrib * f_weight / weight

        if av_state is None and voice_state and voice_state["emotion"]:
            weight = (self.base_weights["voice"] * v_rel * v_weight_mod
                      * self.calibration["voice"])
            modality_contributions["voice"] = vote(
                weight, self._distribution(voice_state))

        if av_state is None and face_state and face_state["emotion"]:
            weight = (self.base_weights["face"] * f_rel * f_weight_mod
                      * self.calibration["face"])
            modality_contributions["face"] = vote(
                weight, self._distribution(face_state))

        raw_probabilities = {}
        target_emotion    = "neutral"
        final_confidence  = 0.0

        if total_active_weight > 0:
            total_contrib = sum(modality_contributions.values())
            if total_contrib > 0:
                for k in modality_contributions:
                    modality_contributions[k] = round(
                        modality_contributions[k] / total_contrib, 2
                    )

            for em in scores:
                raw_probabilities[em] = scores[em] / total_active_weight

            target_emotion   = max(
                raw_probabilities.items(), key=lambda x: x[1]
            )[0]
            final_confidence = raw_probabilities[target_emotion]

        # ── Temporal smoothing ────────────────────────────────────────────────
        alpha            = 0.7
        historical_score = 0.0

        if total_active_weight > 0 and self.emotion_memory:
            history_count = sum(
                1 for e in self.emotion_memory if e == target_emotion
            )
            # Divided by the FULL window, not by how much of it has filled up.
            # Dividing by len() would score one remembered turn as a unanimous
            # history and jump confidence from 0.63 to 0.93 between turns one
            # and two. Against the full window the same run climbs
            # 0.63 -> 0.69 -> 0.75 -> 0.81, which is the gradual rise
            # CONTRACT.md describes.
            historical_score = history_count / self.memory_size

        smoothed_confidence = (
            (alpha * final_confidence) + ((1.0 - alpha) * historical_score)
        )

        self.current_stable_emotion = target_emotion
        if total_active_weight > 0:
            self.emotion_memory.append(target_emotion)

        trend, stability, volatility = self.calculate_dynamics()

        # ── Build full probability output — all 7 core emotions ───────────────
        # Unassigned evidence is uncertainty, not extra support for the winner.
        # The previous winner-complement rule made a lone 0.10 prediction look
        # like 0.94. Spread residual mass equally over the supported core labels.
        core_labels = ("happy", "angry", "sad", "surprised", "fear", "disgust", "neutral")
        residual = max(0.0, 1.0 - sum(raw_probabilities.values())) / len(core_labels)
        probs_output = round_distribution({e: raw_probabilities.get(e, 0.0) + residual
                                           for e in core_labels})

        result = {
            "dominant_emotion": self.current_stable_emotion,
            "confidence":       round(float(smoothed_confidence), 2),
            "emotion_probabilities": {
                k: round(float(v), 2) for k, v in probs_output.items()
            },
            "emotion_dynamics": {
                "trend":      str(trend),
                "stability":  round(float(stability), 2),
                "volatility": round(float(volatility), 2),
            },
            "conflict_analysis": {
                "detected": bool(conflict_detected),
                "type":     str(conflict_type),
                "details":  str(conflict_details),
            },
            "av_fusion": "learned" if av_state is not None else "rules",
            "modality_contributions": {
                k: float(v) for k, v in modality_contributions.items()
            },
            "reliability": {
                "voice": round(float(v_rel), 2),
                "face":  round(float(f_rel), 2),
                "text":  round(float(t_rel), 2),
            },
        }

        print(
            f"\n[FUSION] Overall Emotion: {self.current_stable_emotion.upper()} "
            f"(Conf: {smoothed_confidence:.2f}, Conflict: {conflict_type}, "
            f"AV: {'learned' if av_state is not None else 'rules'})"
        )

        return result
