from collections import deque
from src.core import config
from src.core.emotion_scores import round_distribution
from src.core.emotion_labels import (
    CORE_LABELS, FAMILY, PAYLOAD_LABELS, SCORED_LABELS, family_of, to_payload_label,
)


class EmotionStateManager:
    def __init__(self, memory_size=5, smoothing_alpha=None, switch_score=None,
                 confidence_weight=None):
        """
        Decision-Level Fusion Engine.
        Fuses multimodal emotion estimates using adaptive weighting,
        temporal memory, and conflict resolution.

        smoothing_alpha, switch_score and confidence_weight default to
        EMOTION_SMOOTHING_ALPHA, EMOTION_SWITCH_SCORE and
        CONFIDENCE_CURRENT_WEIGHT in src/core/config.py; see _smooth().
        """
        self.smoothing_alpha = (config.EMOTION_SMOOTHING_ALPHA
                                if smoothing_alpha is None else smoothing_alpha)
        self.switch_score = (config.EMOTION_SWITCH_SCORE
                             if switch_score is None else switch_score)
        self.confidence_weight = (config.CONFIDENCE_CURRENT_WEIGHT
                                  if confidence_weight is None else confidence_weight)
        # The session's smoothed scores, {payload_label: mass}, as reported in
        # the last payload. Empty until the first turn with usable evidence.
        self.smoothed_scores = {}
        # Base weight of each modality, FUSION_WEIGHT_* in src/core/config.py
        # (defaults 0.4 / 0.3 / 0.3). Only the ratios matter.
        self.base_weights = {
            "voice": config.FUSION_WEIGHT_VOICE,
            "face":  config.FUSION_WEIGHT_FACE,
            "text":  config.FUSION_WEIGHT_TEXT,
        }
        # How much a modality's self-reported confidence is worth,
        # FUSION_TRUST_* in config (defaults 0.9 / 0.8 / 1.0). This is a
        # TRUST weight, so it belongs on the weight and not on the confidence
        # value — see fuse() for why that distinction decides whether agreement
        # raises confidence or lowers it.
        self.calibration = {
            "voice": config.FUSION_TRUST_VOICE,
            "face":  config.FUSION_TRUST_FACE,
            "text":  config.FUSION_TRUST_TEXT,
        }
        # Conflict reweighting on the rule-based voice+face path,
        # CONFLICT_TRUSTED_FACTOR / CONFLICT_DOUBTED_FACTOR (defaults 1.5 / 0.5).
        self.conflict_trusted_factor = config.CONFLICT_TRUSTED_FACTOR
        self.conflict_doubted_factor = config.CONFLICT_DOUBTED_FACTOR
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

    @staticmethod
    def _family_scores(scores):
        """{family: summed mass} for a {payload_label: mass} dict."""
        families = {}
        for em, p in scores.items():
            fam = FAMILY[em]
            families[fam] = families.get(fam, 0.0) + p
        return families

    def _smooth(self, turn_scores):
        """
        Blends this turn's scores into the session's smoothed scores.

        Before FYP 2 Phase 3 only `confidence` looked at earlier turns. The
        label was the plain winner of the current turn, so a session that was
        sad for five turns flipped to neutral the moment one turn leaned
        neutral by 0.01, and the payload's probabilities (this turn only) and
        confidence (this turn plus history) described two different things.

        Now the scores themselves are smoothed per session:
            smoothed = alpha * this_turn + (1 - alpha) * previous_smoothed
        and the label, the probabilities and the confidence are all read from
        the smoothed scores. A weak or ambiguous turn no longer flips the
        label; a moderate new emotion takes over after about two turns.

        A clear new emotion is not held back: when this turn's winning family
        differs from the smoothed winner and has at least `switch_score` of
        this turn's evidence, smoothing restarts from this turn and the new
        label is reported at once.

        The first turn has no history, so its scores pass through unchanged.
        That keeps every single-turn result (and the locked accuracy numbers,
        which run one fresh manager per sample) exactly as before.

        Returns (smoothed_scores, switched) where switched is True when the
        clear-new-emotion rule restarted the smoothing.
        """
        previous = self.smoothed_scores
        if not previous:
            return dict(turn_scores), False

        turn_families = self._family_scores(turn_scores)
        turn_family = max(turn_families.items(), key=lambda x: x[1])[0]

        alpha = self.smoothing_alpha
        blended = {
            em: alpha * turn_scores.get(em, 0.0) + (1.0 - alpha) * previous.get(em, 0.0)
            for em in set(turn_scores) | set(previous)
        }
        blended = {em: p for em, p in blended.items() if p > 0.0}
        blended_families = self._family_scores(blended)
        blended_family = max(blended_families.items(), key=lambda x: x[1])[0]

        if (turn_family != blended_family
                and turn_families[turn_family] >= self.switch_score):
            return dict(turn_scores), True
        return blended, False

    def _align_emotion(self, emotion):
        """
        Maps any emotion label to its core family, one of the 7 core states:
        happy, angry, sad, fear, surprised, disgust, neutral.

        Used for the family decision, the temporal history and conflict
        detection. The mapping itself lives in src/core/emotion_labels.py, the
        one table shared by fusion and the LLM adapter, so the two can no
        longer disagree about what a label means.
        """
        return family_of(emotion)

    def _distribution(self, state):
        """
        One modality's reading as {payload_label: probability mass}.

        Soft voting. A modality that sends a full score vector under
        "probabilities" (any label vocabulary: RoBERTa's 28 go_emotions labels,
        SpeechBrain's 4 IEMOCAP labels, the face head's 6 classes) has every
        score mapped through the shared table (src/core/emotion_labels.py) to
        its payload label and added up. "remorse 0.3" stays "guilt 0.3" instead
        of being collapsed to "sad"; fuse() still adds guilt and sad together
        when it picks the family, so "remorse 0.3 + sadness 0.3" counts as 0.6
        for the sad family. Before this, fuse() kept only each modality's top label as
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
                fine = to_payload_label(label)
                if fine:
                    dist[fine] = dist.get(fine, 0.0) + score

        total = sum(dist.values())
        if total <= 0.0:
            return {to_payload_label(state["emotion"]): float(state["confidence"])}
        if total > 1.0:
            dist = {label: mass / total for label, mass in dist.items()}
        return dist

    @staticmethod
    def usable(state):
        """
        The state when it is real evidence, otherwise None.

        A failed model or unreadable modality is absent evidence. It must
        neither dilute another signal nor activate conflict reweighting. The
        pipeline uses the same test to decide whether a modality is reported
        to the tone rules as "unavailable".
        """
        if not state or not state.get("emotion"):
            return None
        confidence = state.get("confidence", 0.0)
        reliability = state.get("reliability", 0.0)
        if not (0.0 < confidence <= 1.0 and 0.0 < reliability <= 1.0):
            return None
        return state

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
        elif v_emo == "angry" and self._text_reads_positive(text_state):
            # Words vs voice (flaw #7). "Fine, really. Great." said in an
            # angry voice: the words alone read happy, so text-and-voice turns
            # without a camera never reported anything. Checked only when no
            # face/voice pattern matched, so those keep their meaning. Like
            # the other types this names a pattern in the predictions, not a
            # proven intent: the LLM should treat it as "possible".
            conflict_flag    = True
            conflict_type    = "possible_sarcasm"
            conflict_details = "Words read positive but voice indicates anger."

        return conflict_flag, conflict_type, conflict_details

    def _text_reads_positive(self, text_state):
        """
        True when the words clearly lean happy: the happy family holds at
        least SARCASM_TEXT_SHARE of the text model's mass for this turn.
        """
        if not text_state:
            return False
        families = self._family_scores(self._distribution(text_state))
        total = sum(families.values())
        if total <= 0.0:
            return False
        top = max(families.items(), key=lambda x: x[1])[0]
        return top == "happy" and families[top] / total >= config.SARCASM_TEXT_SHARE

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
        calibration. The dominant FAMILY is the one with the most combined
        score; dominant_emotion is the strongest label inside it.
        """
        usable = self.usable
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
                # Voice is harder to fake than a smile or a neutral face.
                v_weight_mod = self.conflict_trusted_factor
                f_weight_mod = self.conflict_doubted_factor
            elif conflict_type == "internal_sadness":
                # A sad face behind a level voice: trust the face.
                f_weight_mod = self.conflict_trusted_factor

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
            if weight > 0:
                # Both weights can be set to 0 in config; then neither counts.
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
        smoothed          = {}
        switched          = False
        family_scores     = {}
        target_family     = "neutral"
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

            # This turn's scores blended with the session's earlier turns
            # (see _smooth). Everything below reads the SMOOTHED scores, so
            # the label, the probabilities and the confidence agree.
            smoothed, switched = self._smooth(raw_probabilities)
            self.smoothed_scores = smoothed

            # Two-level decision (see src/core/emotion_labels.py).
            # 1. The family with the most combined score wins. This is the
            #    same 7-class decision as before the shared label table, so
            #    splitting "sad" into sad/guilt/shame cannot make a sad turn
            #    lose to a weaker happy one.
            family_scores = self._family_scores(smoothed)
            target_family = max(family_scores.items(), key=lambda x: x[1])[0]
            # 2. Inside that family, the label with the most score is named.
            #    On a tie the plain family label wins ("sad" over "guilt"), so
            #    a specific label is only reported when the evidence says so.
            members = [em for em in smoothed if FAMILY[em] == target_family]
            target_emotion = max(
                members,
                key=lambda em: (smoothed[em], em == target_family),
            )
            # Confidence starts from the FAMILY's smoothed strength of
            # evidence: how sure the system is about "sad", whichever of
            # sad/guilt/shame it names. It is the same number the payload
            # reports for the named label (before residual uncertainty).
            final_confidence = family_scores[target_family]

        # ── Persistence ───────────────────────────────────────────────────────
        # confidence = weight * smoothed family score
        #            + (1 - weight) * share of recent turns with this family
        alpha            = self.confidence_weight
        historical_score = 0.0

        if total_active_weight > 0 and self.emotion_memory:
            history_count = sum(
                1 for e in self.emotion_memory if e == target_family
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

        # History is kept per FAMILY, so "sad" then "guilt" counts as the
        # emotion persisting rather than as a flip.
        self.current_stable_emotion = target_emotion
        if total_active_weight > 0:
            self.emotion_memory.append(target_family)

        trend, stability, volatility = self.calculate_dynamics()

        # ── Build full probability output — all 15 payload labels ─────────────
        # Winning family: its whole score is reported on the named label, as
        # the v1.5 refinement did ("sad 0.30 + guilt 0.25" -> guilt 0.55 when
        # guilt is named). The named label's score therefore equals the
        # family's, and it stays the largest key in the payload, because no
        # other family (and so no label inside one) has more.
        # Other families keep their labels apart, so a runner-up "anxiety" or
        # "frustration" is visible instead of being folded into fear/angry.
        spread = {e: 0.0 for e in SCORED_LABELS}
        # These are the SMOOTHED scores (this turn blended with earlier turns),
        # the same basis the label and confidence come from.
        for em, p in smoothed.items():
            key = target_emotion if FAMILY[em] == target_family else em
            spread[key] += p
        # Unassigned evidence is uncertainty, not extra support for the winner.
        # The previous winner-complement rule made a lone 0.10 prediction look
        # like 0.94. Spread residual mass equally over the seven families (on
        # the family label, or on the named label for the winning family).
        residual = max(0.0, 1.0 - sum(smoothed.values())) / len(CORE_LABELS)
        for e in CORE_LABELS:
            spread[target_emotion if e == target_family else e] += residual
        rounded = round_distribution(spread)
        probs_output = {e: rounded.get(e, 0.0) for e in PAYLOAD_LABELS}

        result = {
            "dominant_emotion": self.current_stable_emotion,
            # The core family of dominant_emotion (one of the 7). Used by the
            # accuracy scripts, which score against 7-class gold labels.
            "dominant_family":  target_family,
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
            # Diagnostics only (not in the LLM payload): this turn's own
            # family scores before smoothing, and whether a clear new emotion
            # restarted the smoothing on this turn.
            "turn_family_scores": {
                k: round(float(v), 3)
                for k, v in self._family_scores(raw_probabilities).items()
            },
            "smoothing_restarted": bool(switched),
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
