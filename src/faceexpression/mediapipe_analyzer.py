"""
src/faceexpression/mediapipe_analyzer.py
========================================
Reads facial emotion from video frames using MediaPipe, replacing the OpenFace
subprocess.

Why the swap
------------
OpenFace is a Windows-only .exe that reads a camera device or a video file. Both
properties are fatal for a hosted Linux service. MediaPipe is a pip package that
consumes frames directly, so it works in a container and on browser-supplied
video.

What is preserved
-----------------
The same five labels (Happy, Surprised, Angry, Sad, Neutral) and the same
face_state contract the fusion engine already consumes, so nothing downstream
changes.

What is different, honestly
---------------------------
OpenFace emitted BINARY Action Unit flags from classifiers trained on
FACS-coded data. MediaPipe emits CONTINUOUS blendshape scores, which are rig
coefficients for animating a face rather than anatomical muscle codings. They
correspond closely enough for these rules, but the thresholds below are
sensitive to lighting, camera and individual face shape in a way OpenFace's
person-normalised AUs were not. Expect to tune THRESHOLD against real footage.
"""

import os
import threading
from contextlib import contextmanager

# Blendshape names → the Action Unit each one stands in for.
#   AU01 inner brow raise  → browInnerUp
#   AU02 outer brow raise  → browOuterUpLeft/Right
#   AU04 brow lowerer      → browDownLeft/Right
#   AU06 cheek raiser      → cheekSquintLeft/Right
#   AU07 lid tightener     → eyeSquintLeft/Right
#   AU12 lip corner puller → mouthSmileLeft/Right
#   AU15 corner depressor  → mouthFrownLeft/Right
#   AU26 jaw drop          → jawOpen
AU_BLENDSHAPES = {
    "AU01": ("browInnerUp",),
    "AU02": ("browOuterUpLeft", "browOuterUpRight"),
    "AU04": ("browDownLeft", "browDownRight"),
    "AU06": ("cheekSquintLeft", "cheekSquintRight"),
    "AU07": ("eyeSquintLeft", "eyeSquintRight"),
    "AU12": ("mouthSmileLeft", "mouthSmileRight"),
    "AU15": ("mouthFrownLeft", "mouthFrownRight"),
    "AU26": ("jawOpen",),
}

# Above this, a blendshape counts as "present", standing in for OpenFace's
# binary flag. Deliberately a single tunable rather than per-AU values until
# there is real footage to tune against.
THRESHOLD = 0.35

# How much REAL TIME the per-frame smoothing vote covers.
#
# Expressed in seconds rather than frames on purpose. The two callers sample at
# different rates — uploads at UPLOAD_VIDEO_FPS (5), live calls at
# LIVE_VIDEO_FPS (5 by default; 3 before), both in src/core/config.py — so a fixed frame
# count would mean they smoothed over different durations, and the same footage
# would read differently depending on which path it arrived through. They
# previously used 10 and 5 frames, which happened to land near each other in
# time by coincidence rather than design.
SMOOTHING_SECONDS = 2.0


def _smoothing_window(fps: float) -> int:
    """Frames needed to cover SMOOTHING_SECONDS at the given sample rate."""
    return max(1, round(SMOOTHING_SECONDS * fps))


# ── One meaning for face confidence (flaw #9) ─────────────────────────────────
# Face "confidence" means one thing whichever reader is active: the chance that
# the face label is right. The trained head's softmax score already means that;
# the rule reading's did not.
#
# The rules used to report the SHARE OF FRAMES that voted for the winning
# label. That is agreement between frames, not correctness: on 810 CREMA-D
# clips (fusion_train + validation actors, never the locked test actors) the
# rules averaged 0.90 "confidence" while being right 37% of the time. The head
# averaged 0.58 and was right 53-64% of the time, close to what it claims at
# every level (0.3 -> 42% right, 0.6 -> 64%, 0.9 -> 78%). So switching
# USE_LEARNED_HEADS changed what the number meant, and fusion trusted a
# rule-based face far more than its record deserves.
#
# The rule frame shares are therefore shrunk toward an even spread over the
# five rule labels:
#     p(label) = RULE_CONFIDENCE_SCALE * share(label)
#              + (1 - RULE_CONFIDENCE_SCALE) / 5
# The winning label does not change (the order of the labels is kept), only
# the size of the numbers. A unanimous clip now reads 0.40 and a 50/50 split
# 0.28. 0.25 was fitted on the 360 fusion_train clips so that the average
# confidence equals the accuracy (0.377 vs 0.375), then checked on the 450
# validation clips: 0.375 vs 0.373; calibration error 0.53 -> 0.01.
# Re-measure with the rules or the thresholds changed.
RULE_CONFIDENCE_SCALE = 0.25
RULE_LABELS = ("Happy", "Surprised", "Angry", "Sad", "Neutral")


def _rule_probabilities(smoothed: list) -> dict:
    """The rule reading as a probability over the five rule labels (see above)."""
    from collections import Counter
    counts = Counter(smoothed)
    spread = (1.0 - RULE_CONFIDENCE_SCALE) / len(RULE_LABELS)
    return {label: RULE_CONFIDENCE_SCALE * counts.get(label, 0) / len(smoothed) + spread
            for label in RULE_LABELS}


def _transitions(labels: list) -> float:
    """Share of frame-to-frame steps where the label changes."""
    if len(labels) < 2:
        return 0.0
    return sum(1 for i in range(1, len(labels)) if labels[i] != labels[i - 1]) / len(labels)


def _read_face(emotions: list, blendshape_frames: list, frames_with_face: int,
               frames_total: int, fps: float) -> tuple:
    """
    One face_state from per-frame readings, shared by the upload and live paths.

    Returns (timeline_labels, face_state). The timeline labels come from the
    SAME reader as the clip's emotion: the head when it runs, the rules
    otherwise. Before, the timeline and the instability were always built from
    the rule labels while the emotion came from the head, so the two could
    disagree (flaw #9).
    """
    from collections import Counter
    window = _smoothing_window(fps)
    smoothed = _smooth(emotions, window=window)
    dominant = Counter(smoothed).most_common(1)[0][0]
    probabilities = _rule_probabilities(smoothed)

    rule_state = {
        "source":      "face",
        "emotion":     dominant,
        # Chance the label is right, on the same scale as the head's score.
        "confidence":  probabilities[dominant],
        # Reliability = how much of the clip actually contained a readable
        # face. The OpenFace path hardcoded this to 1.0 regardless of tracking
        # quality; a caller who looked away for most of the turn should carry
        # less weight in fusion.
        "reliability": frames_with_face / frames_total if frames_total else 0.0,
        "instability": _transitions(emotions),
        # The whole rule reading, so fusion can soft-vote with it instead of
        # keeping only the top label.
        "probabilities": probabilities,
    }

    state = _apply_learned_head(rule_state, blendshape_frames)
    if state is rule_state:
        return smoothed, rule_state

    # The head ran: describe change over time with the head too.
    labels = _head_window_labels(blendshape_frames, window)
    if labels:
        state["instability"] = _transitions(labels)
        state["rule_instability"] = rule_state["instability"]
        return labels, state
    return smoothed, state


def _head_window_labels(blendshape_frames: list, window: int) -> list:
    """
    The head's label for each frame, read over the trailing smoothing window.

    The head was trained on whole CREMA-D clips (2-3 s), so each frame is read
    together with the frames of the last SMOOTHING_SECONDS, which is about the
    same length. Returns [] if the head cannot run.
    """
    from src.core import crema_heads
    labels = []
    try:
        for i in range(len(blendshape_frames)):
            start = max(0, i - max(1, window) + 1)
            reading = crema_heads.predict_face(blendshape_frames[start:i + 1])
            labels.append(reading["emotion"].capitalize())
    except Exception as exc:
        print(f"[MediaPipe] Head timeline failed, keeping rule timeline: {exc}")
        return []
    return labels

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "external", "mediapipe", "face_landmarker.task",
)

# ── Landmarker pool ───────────────────────────────────────────────────────────
# There used to be ONE landmarker behind a module-level lock, and analyze_frames
# held that lock for its entire frame loop. With one caller that is fine. With
# several it is not: one caller's batch locked out everyone else for its whole
# duration, so the lock delivered no parallelism at all and added contention on
# top of it.
#
# MediaPipe's detect() is C++ and does release the GIL, so separate instances DO
# run in parallel. But an instance per connection grows without bound and would
# oversubscribe the same cores that Whisper and SpeechBrain are already
# saturating — and those are the real bottleneck, not the face.
#
# So: a small fixed pool, leased through a queue. The queue doubles as admission
# control — when every instance is busy, the next caller waits rather than
# piling more work onto a saturated CPU.
#
# Building an instance is cheap (~90ms, 3.8MB bundle), so the pool is created
# lazily on first use rather than at import.

from src.core.config import FACE_POOL_WORKERS as POOL_SIZE

_pool: "queue.Queue" = None
_pool_lock = threading.Lock()


def _build_landmarker():
    if not os.path.isfile(MODEL_PATH):
        raise RuntimeError(
            f"MediaPipe face model missing at {MODEL_PATH}. "
            f"Run: python scripts/download_models.py"
        )

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def _get_pool():
    global _pool
    if _pool is not None:
        return _pool

    with _pool_lock:
        if _pool is not None:
            return _pool

        import queue as _queue
        pool = _queue.Queue()
        for _ in range(max(1, POOL_SIZE)):
            pool.put(_build_landmarker())
        _pool = pool
        print(f"[MediaPipe] Face landmarker pool ready ({POOL_SIZE} instances).")
        return _pool


@contextmanager
def lease_landmarker(timeout: float = 30.0):
    """
    Borrows a landmarker for the duration of the block.

    Always returned, including on exception — a leaked instance would shrink
    the pool permanently and eventually deadlock every caller.
    """
    pool = _get_pool()
    try:
        landmarker = pool.get(timeout=timeout)
    except Exception:
        raise RuntimeError(
            "No face landmarker became available within "
            f"{timeout}s — the server is overloaded."
        )
    try:
        yield landmarker
    finally:
        pool.put(landmarker)


def _scores(blendshapes) -> dict:
    return {c.category_name: c.score for c in blendshapes}


def _au_active(scores: dict, au: str) -> bool:
    """True when any blendshape standing in for this Action Unit is present."""
    return any(scores.get(name, 0.0) >= THRESHOLD for name in AU_BLENDSHAPES[au])


def classify_frame(scores: dict) -> str:
    """
    Conservative expression rules over blendshapes, not a trained emotion head.

    An open jaw also occurs during speech, and cheek squint alone is not a
    smile. Require supporting expression cues instead of treating either as
    sufficient evidence. These rules still need validation on labeled footage.
    """
    # Happy — a visible smile. Cheek squint alone can be glare or eye closure.
    if _au_active(scores, "AU12"):
        return "Happy"

    # Surprise needs raised brows plus an open jaw or widened eyes.
    brows_raised = _au_active(scores, "AU01") and _au_active(scores, "AU02")
    eyes_wide = any(scores.get(name, 0.0) >= THRESHOLD
                    for name in ("eyeWideLeft", "eyeWideRight"))
    if brows_raised and (_au_active(scores, "AU26") or eyes_wide):
        return "Surprised"

    # Angry — brow lowerer AND lid tightener, both required
    if _au_active(scores, "AU04") and _au_active(scores, "AU07"):
        return "Angry"

    # Sad — inner brow raise with lip corner depressor, or the depressor alone
    if _au_active(scores, "AU15"):
        return "Sad"

    return "Neutral"


def _read_frames(frames: list, decode, what: str) -> tuple:
    """
    The per-frame loop shared by the upload path and the live path.

    frames is any list (file paths or JPEG bytes); decode turns one item into
    an RGB numpy array, or None to skip it. Everything after decoding (face
    detection, blendshape scores, rule label per frame) is identical for both
    paths, so it lives here once instead of in two near-copies (flaw #17).

    Returns (emotions, blendshape_frames, frames_with_face).
    """
    import mediapipe as mp
    from src.core import bakeoff_models

    emotions = []
    blendshape_frames = []
    frames_with_face = 0

    # One lease for the whole batch. A batch is processed as a unit, so holding
    # an instance for its duration is right, and the pool means other callers
    # still have their own instances to work with.
    with lease_landmarker() as landmarker:
        for frame in frames:
            try:
                rgb = decode(frame)
                if rgb is None:
                    continue

                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(image)

                if not result.face_blendshapes:
                    continue

                frames_with_face += 1
                scores = _scores(result.face_blendshapes[0])
                if bakeoff_models.face_on():
                    # Experimental FACE_MODEL=emotieff; a failure here costs
                    # this frame's image features, not the frame.
                    try:
                        scores[bakeoff_models.EFF_KEY] = bakeoff_models.frame_features(
                            rgb, result.face_landmarks[0])
                    except Exception as exc:
                        print(f"[MediaPipe] EmotiEffLib features failed: {exc}")
                blendshape_frames.append(scores)
                emotions.append(classify_frame(scores))

            except Exception as exc:
                print(f"[MediaPipe] {what} failed: {exc}")

    return emotions, blendshape_frames, frames_with_face


def _decode_file(path: str):
    """Reads one frame file as RGB (upload path, files written by ffmpeg)."""
    import numpy as np
    from PIL import Image

    # Load fully and close immediately. PIL keeps a lazy file handle
    # otherwise, which blocks the cleanup rmtree on Windows.
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def _decode_jpeg(raw: bytes):
    """Decodes one in-memory JPEG as RGB (live path), or None if unreadable."""
    import cv2
    import numpy as np

    buf = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    # OpenCV decodes BGR; MediaPipe expects SRGB.
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def analyze_frames(frame_paths: list) -> tuple:
    """
    Reads every sampled frame and aggregates one face_state.

    Returns (timeline_str, face_state | None). face_state is None when no face
    was found in any frame — a legitimate outcome for a video shot in the dark
    or pointed at a ceiling, and the fusion engine already handles a missing
    face modality.
    """
    emotions, blendshape_frames, frames_with_face = _read_frames(
        frame_paths, _decode_file, "Frame",
    )

    if not emotions:
        return ("No face detected in any frame.", None)

    from src.core.config import UPLOAD_VIDEO_FPS
    labels, face_state = _read_face(emotions, blendshape_frames, frames_with_face,
                                    len(frame_paths), UPLOAD_VIDEO_FPS)
    return (_timeline(labels), face_state)


def _apply_learned_head(face_state: dict, blendshape_frames: list) -> dict:
    """
    Replaces the rule label with the trained face head's reading for the clip.

    The rules above still run per frame. The clip's emotion, and its
    confidence, come from the head promoted after the CREMA-D
    locked test (36% -> 60% accuracy; it detects sad, disgust and fear, which
    the rules could not). It never outputs "Surprised". With
    USE_LEARNED_HEADS=false, or if the head cannot run, the rule reading stays.
    Either way `confidence` is the chance the label is right (see
    RULE_CONFIDENCE_SCALE), and _read_face builds the timeline and the
    instability from whichever reader produced the label.

    `head_raw_probabilities` is kept for the learned voice+face fusion step.
    """
    from src.core import bakeoff_models, crema_heads
    if not blendshape_frames or not crema_heads.enabled():
        return face_state
    try:
        reading = crema_heads.predict_face(blendshape_frames)
    except Exception as exc:
        print(f"[MediaPipe] Face head failed, keeping rule reading: {exc}")
        return face_state
    learned = dict(face_state)
    learned.update({
        "emotion":                reading["emotion"].capitalize(),
        "confidence":             reading["confidence"],
        "rule_emotion":           face_state["emotion"],
        # The head's full distribution replaces the rule frame shares, so
        # fusion soft-votes with the same reading the label came from.
        "probabilities":          reading["probabilities"],
        "rule_probabilities":     face_state.get("probabilities"),
        "head_probabilities":     reading["probabilities"],
        "head_raw_probabilities": reading["raw_probabilities"],
        "model":                  ("bakeoff_face_head_v1" if bakeoff_models.face_on()
                                   else "crema_face_head_v1"),
    })
    return learned


def _smooth(emotions: list, window: int = 10) -> list:
    """Sliding-window majority vote, damping single-frame noise."""
    from collections import Counter
    out = []
    for i in range(len(emotions)):
        start = max(0, i - max(1, window) + 1)
        out.append(Counter(emotions[start:i + 1]).most_common(1)[0][0])
    return out


def _timeline(smoothed: list) -> str:
    """
    Collapses the per-frame labels into readable spans.

    Built in memory and returned; nothing is written to disk. The previous
    implementation wrote two fixed paths, so concurrent requests overwrote each
    other's output and could raise PermissionError on Windows.
    """
    if not smoothed:
        return ""

    from src.core.config import UPLOAD_VIDEO_FPS
    seconds_per_frame = 1.0 / UPLOAD_VIDEO_FPS

    lines = []
    current, start_idx = smoothed[0], 0

    for i in range(1, len(smoothed) + 1):
        if i == len(smoothed) or smoothed[i] != current:
            lines.append(
                f"{start_idx * seconds_per_frame:.2f}s - "
                f"{i * seconds_per_frame:.2f}s : {current}"
            )
            if i < len(smoothed):
                current, start_idx = smoothed[i], i

    return "\n".join(lines)


# ── Live path ─────────────────────────────────────────────────────────────────

def analyze_jpeg_frames(jpeg_frames: list) -> dict | None:
    """
    Aggregates a face_state from JPEG frames held in memory.

    The live-call counterpart to analyze_frames(). The batch path reads files
    written by ffmpeg; here the frames arrive over a WebSocket and are never
    touched by disk, so there is nothing to clean up and no path to collide on.

    Decodes with OpenCV rather than PIL — measured ~1.7x faster, and it hands
    back a numpy array directly instead of going through an Image object.

    Returns the same face_state shape the fusion engine already consumes, or
    None when no face was found in any frame (a real outcome: bad lighting, or
    the caller stepped out of frame).
    """
    if not jpeg_frames:
        return None

    emotions, blendshape_frames, frames_with_face = _read_frames(
        jpeg_frames, _decode_jpeg, "Live frame",
    )

    if not emotions:
        return None

    # The browser sends video at LIVE_VIDEO_FPS; smoothing covers the same real
    # duration here as it does on the upload path.
    from src.core.config import LIVE_VIDEO_FPS
    _labels, face_state = _read_face(emotions, blendshape_frames, frames_with_face,
                                     len(jpeg_frames), LIVE_VIDEO_FPS)
    return face_state
