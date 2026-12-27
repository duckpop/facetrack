"""The model files: where they are kept and where they come from (``facetrack-download-models``)."""

import os
from typing import Optional

MODEL_DIR = os.path.join(os.path.expanduser("~"), ".cache", "facetrack")
YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
GESTURES = "gesture_recognizer.task"

# file -> (what it is for, where to download it)
MODELS = {
    YUNET: ("YuNet face detector",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET),
    SFACE: ("SFace face recognition (follow mode)",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/" + SFACE),
    GESTURES: ("MediaPipe gesture recognizer (hand gestures)",
               "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/"
               + GESTURES),
}


def is_model(path: str) -> bool:
    """There, and not just a small Git LFS pointer or error page."""
    return os.path.exists(path) and os.path.getsize(path) > 10000


def find_model(name: str, path: Optional[str] = None) -> str:
    """The model's path (``path`` if given); FileNotFoundError if it isn't there."""
    path = path or os.path.join(MODEL_DIR, name)
    if not is_model(path):
        raise FileNotFoundError(f"{path} not found, run facetrack-download-models "
                                "(or: ros2 run facetrack_ros download_models)")
    return path
