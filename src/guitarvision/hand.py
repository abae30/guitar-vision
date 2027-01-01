"""Hand landmarks from MediaPipe."""

from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from guitarvision import downloads

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def model_path() -> Path:
    return downloads.fetch("hand_landmarker.task", MODEL_URL)


class HandTracker:
    """Use as a context manager; feed it RGB frames in time order."""

    def __init__(self):
        self._landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        ))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._landmarker.close()

    def detect(self, rgb, timestamp_ms: int) -> list[list[tuple[float, float]]]:
        """Return each hand as 21 (x, y) points in pixels."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        height, width = rgb.shape[:2]
        return [[(p.x * width, p.y * height) for p in hand] for hand in result.hand_landmarks]
