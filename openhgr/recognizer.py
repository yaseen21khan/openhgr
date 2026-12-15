"""
GestureRecognizer: configurable two-handed hand-gesture recognition from video.

Pipeline per frame:
  BGR frame -> RGB -> MediaPipe Tasks HandLandmarker (2 hands)
  -> 126-value vector [left 21x(x,y,z), right 21x(x,y,z)]
  -> standardisation (mean/scale from scaler.json)
  -> MLP classifier (ONNX Runtime) -> masked arg-max over the active gestures.

Inference needs only mediapipe, onnxruntime, numpy and opencv: no TensorFlow,
no scikit-learn, no pickled objects.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections import Counter, deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from .labels import GestureLabel, load_all_labels, resolve_gesture_subset

MODELS_DIR = Path(__file__).parent / "models"
ONNX_MODEL_PATH = MODELS_DIR / "gesture_model.onnx"
SCALER_PATH = MODELS_DIR / "scaler.json"
HAND_LANDMARKER_FILENAME = "hand_landmarker.task"

# Official MediaPipe-hosted hand-landmark model. Not shipped in the wheel;
# downloaded once on first use into a per-user cache directory.
HAND_LANDMARKER_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

NUM_LANDMARKS_PER_HAND = 21
NUM_COORDS = 3  # x, y, z
FEATURES_PER_HAND = NUM_LANDMARKS_PER_HAND * NUM_COORDS  # 63
TOTAL_FEATURES = FEATURES_PER_HAND * 2  # 126 (left hand + right hand)


def cache_dir() -> Path:
    """Per-user cache directory (override with the OPENHGR_CACHE_DIR variable)."""
    env = os.environ.get("OPENHGR_CACHE_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "openhgr"


def ensure_hand_landmarker_model() -> Path:
    """
    Return a path to hand_landmarker.task. A copy bundled next to the package
    models (as in the stand-alone executables) is used if present; otherwise
    the file is downloaded once into cache_dir().
    """
    bundled = MODELS_DIR / HAND_LANDMARKER_FILENAME
    if bundled.exists():
        return bundled
    cached = cache_dir() / HAND_LANDMARKER_FILENAME
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe hand-landmark model (first run only) to {cached} ...")
        tmp = cached.with_suffix(".part")
        urllib.request.urlretrieve(HAND_LANDMARKER_TASK_URL, tmp)
        tmp.replace(cached)
    return cached


class GestureRecognizer:
    """
    Usage:
        gr = GestureRecognizer(
            gestures=["G06", "G07", "G11"],                      # any subset
            label_aliases={"G06": "start", "G07": "stop"},        # your own names
        )
        label, confidence = gr.predict(bgr_frame)   # single frame
        # or, smoothed over the last N frames:
        gr.push_frame(bgr_frame)
        label, votes = gr.consensus_label()
    """

    def __init__(
        self,
        gestures: list[str] | None = None,
        label_aliases: dict[str, str] | None = None,
        labels_path: Path | str | None = None,
        onnx_model_path: Path | str = ONNX_MODEL_PATH,
        scaler_path: Path | str = SCALER_PATH,
        hand_landmarker_path: Path | str | None = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        smoothing_window: int = 15,
    ):
        onnx_model_path = Path(onnx_model_path)
        if not onnx_model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {onnx_model_path}.")

        self._all_labels: list[GestureLabel] = (
            load_all_labels(labels_path) if labels_path else load_all_labels()
        )
        self._display_names = self._build_display_names(label_aliases)
        self._active_labels: list[GestureLabel] = resolve_gesture_subset(
            gestures, self._all_labels
        )
        self._active_indices = np.array(
            [g.class_index for g in self._active_labels], dtype=np.int64
        )

        with open(scaler_path, encoding="utf-8") as f:
            scaler = json.load(f)
        self._mean = np.array(scaler["mean"], dtype=np.float32)
        self._scale = np.array(scaler["scale"], dtype=np.float32)
        if self._mean.shape != (TOTAL_FEATURES,) or self._scale.shape != (TOTAL_FEATURES,):
            raise ValueError(f"{scaler_path}: mean and scale must have {TOTAL_FEATURES} values.")

        self._session = ort.InferenceSession(
            str(onnx_model_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        n_out = self._session.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != len(self._all_labels):
            raise ValueError(
                f"The label table has {len(self._all_labels)} rows but the model "
                f"has {n_out} outputs."
            )

        model_path = Path(hand_landmarker_path) if hand_landmarker_path else ensure_hand_landmarker_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0

        self._label_window: deque[str] = deque(maxlen=smoothing_window)

    def _build_display_names(self, aliases: dict[str, str] | None) -> dict[int, str]:
        """class_index -> name returned to the application (original unless aliased)."""
        names = {g.class_index: g.name for g in self._all_labels}
        if not aliases:
            return names
        by_lower = {g.name.lower(): g for g in self._all_labels}
        unknown = [k for k in aliases if k.strip().lower() not in by_lower]
        if unknown:
            raise ValueError(
                f"label_aliases refers to unknown gesture(s): {unknown}. "
                f"Valid names: {', '.join(g.name for g in self._all_labels)}"
            )
        for original, custom in aliases.items():
            names[by_lower[original.strip().lower()].class_index] = custom
        values = list(names.values())
        clashes = sorted({v for v in values if values.count(v) > 1})
        if clashes:
            raise ValueError(f"label_aliases gives several gestures the same name: {clashes}")
        return names

    @property
    def active_gestures(self) -> list[str]:
        return [self._display_names[g.class_index] for g in self._active_labels]

    @property
    def all_gestures(self) -> list[str]:
        return [self._display_names[g.class_index] for g in self._all_labels]

    def _extract_landmarks(self, rgb_frame: np.ndarray) -> np.ndarray | None:
        import mediapipe as mp

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self._frame_timestamp_ms += 33  # ~30 fps step; only needs to be monotonic
        result = self._landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

        if not result.hand_landmarks or not result.handedness:
            return None

        left = right = None
        for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32
            ).flatten()
            label = handedness[0].category_name  # "Left" or "Right"
            if label == "Left":
                left = coords
            elif label == "Right":
                right = coords

        if left is None or right is None:
            return None  # the classifier was trained on frames with both hands
        return np.concatenate([left, right])

    def predict(self, bgr_frame: np.ndarray) -> tuple[str | None, float]:
        """
        Recognise a single BGR frame (as read by cv2.VideoCapture).
        Returns (gesture_name, confidence), or (None, 0.0) when both hands are
        not detected. Confidence = p_best / (sum of p over the active gestures + 1e-9).
        """
        # MediaPipe needs a C-contiguous buffer; a reversed-channel view is not.
        rgb_frame = np.ascontiguousarray(bgr_frame[:, :, ::-1])
        landmarks = self._extract_landmarks(rgb_frame)
        if landmarks is None or landmarks.shape[0] != TOTAL_FEATURES:
            return None, 0.0

        standardized = (landmarks - self._mean) / self._scale
        probs = self._session.run(
            None, {self._input_name: standardized.reshape(1, -1).astype(np.float32)}
        )[0][0]

        subset = probs[self._active_indices]
        best_local = int(np.argmax(subset))
        best_global = int(self._active_indices[best_local])
        confidence = float(subset[best_local] / (subset.sum() + 1e-9))
        return self._display_names[best_global], confidence

    # --- optional smoothing over the last N frames that yielded a prediction
    def push_frame(self, bgr_frame: np.ndarray) -> tuple[str | None, float]:
        label, confidence = self.predict(bgr_frame)
        if label is not None:
            self._label_window.append(label)
        return label, confidence

    def consensus_label(self) -> tuple[str | None, int]:
        """Most frequent label in the smoothing window, and its count."""
        if not self._label_window:
            return None, 0
        label, count = Counter(self._label_window).most_common(1)[0]
        return label, count

    def reset(self) -> None:
        """Clear the smoothing window."""
        self._label_window.clear()

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
