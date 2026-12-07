"""Facial landmark detection with MediaPipe Face Landmarker (478 points)."""
from __future__ import annotations

import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (FaceLandmarker, FaceLandmarkerOptions,
                                           RunningMode)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "models", "face_landmarker.task")


def ensure_model(path: str = DEFAULT_MODEL) -> str:
    """Download the landmark model (~3.6 MB) the first time it is needed."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading face landmark model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class FaceLandmarkDetector:
    """Thin wrapper. mode='video' for webcam/video streams, 'image' for datasets."""

    def __init__(self, mode: str = "video", model_path: str = DEFAULT_MODEL,
                 min_confidence: float = 0.5):
        model_path = ensure_model(model_path)
        # Loading from bytes avoids MediaPipe problems with non-ASCII paths on Windows
        with open(model_path, "rb") as f:
            base = BaseOptions(model_asset_buffer=f.read())
        self.mode = RunningMode.VIDEO if mode == "video" else RunningMode.IMAGE
        options = FaceLandmarkerOptions(
            base_options=base,
            running_mode=self.mode,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._last_ts = -1
        self._t0 = time.perf_counter()

    def detect(self, bgr_frame, timestamp_ms: int | None = None):
        """Return the list of 478 normalized landmarks, or None if no face."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.mode == RunningMode.VIDEO:
            # VIDEO mode needs a timestamp that always increases.
            # By default we use our own clock (ms since this detector was created).
            if timestamp_ms is None:
                timestamp_ms = (time.perf_counter() - self._t0) * 1000
            ts = int(timestamp_ms)
            ts = max(ts, self._last_ts + 1)          # must be strictly increasing
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        return result.face_landmarks[0]

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
