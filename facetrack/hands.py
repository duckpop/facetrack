"""Hand landmarks + gesture labels with MediaPipe's Gesture Recognizer (laptop / ROS side).

Install: ``pip install --no-deps mediapipe`` plus ``absl-py certifi "flatbuffers~=25.9"
sounddevice matplotlib`` (``--no-deps`` keeps pip from replacing your OpenCV).
Model: ``facetrack-download-models`` (or ``ros2 run facetrack_ros download_models``)
saves gesture_recognizer.task to ~/.cache/facetrack/.
"""

from __future__ import annotations

import os
import time
from typing import List, Optional

import cv2

from .draw import draw_gestures
from .gestures import GestureResult, GestureTracker, Hand

DEFAULT_MODEL_DIR = os.path.join(os.path.expanduser("~"), ".cache", "facetrack")
GESTURE_FILE = "gesture_recognizer.task"
GESTURE_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
               "gesture_recognizer/float16/latest/gesture_recognizer.task")


class MediaPipeHands:
    def __init__(self, model_path: Optional[str] = None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        model_path = model_path or os.path.join(DEFAULT_MODEL_DIR, GESTURE_FILE)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"gesture model not found at {model_path}; run the download_models tool")
        self.mp = mp
        opts = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=2)
        self.rec = vision.GestureRecognizer.create_from_options(opts)
        self._last_ms = -1

    def __call__(self, img_bgr, t_s: float) -> List[Hand]:
        h, w = img_bgr.shape[:2]
        ms = max(int(t_s * 1000), self._last_ms + 1)   # VIDEO mode needs increasing timestamps
        self._last_ms = ms
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        r = self.rec.recognize_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        hands = []
        for i, lms in enumerate(r.hand_landmarks):
            label = r.gestures[i][0].category_name if i < len(r.gestures) and r.gestures[i] else ""
            hands.append(Hand([(p.x * w, p.y * h) for p in lms], label))
        return hands


def try_make_hands(model_path: Optional[str] = None, log=print) -> Optional[MediaPipeHands]:
    """MediaPipeHands, or None (with a helpful message) if mediapipe/model is missing."""
    try:
        return MediaPipeHands(model_path)
    except ImportError:
        log("gestures off: mediapipe not installed (see docs/ROS2.md, 'Hand gestures')")
    except FileNotFoundError as e:
        log(f"gestures off: {e}")
    except OSError as e:
        log(f"gestures off: mediapipe could not load ({e}); on Ubuntu: sudo apt install libegl1 libgles2")
    return None


class GestureEngine:
    """Hands -> gestures -> photos, shared by the laptop app and the ROS 2 node."""

    def __init__(self, hands: MediaPipeHands, photo_dir: str = "~/facetrack_photos", detect_width: int = 640):
        self.hands = hands
        self.tracker = GestureTracker()
        self.photo_dir = os.path.expanduser(photo_dir)
        self.detect_width = detect_width
        self._flash_until = 0.0
        self._msg_until = 0.0
        self._msg = ""

    def step(self, img_bgr, t: float, allow):
        """Returns (GestureResult, saved photo path or None).  img_bgr is the raw frame
        (the photo is saved without any overlay).  allow: gestures active in the current
        flight mode (see pipeline.mode_gestures); empty = hand detection is skipped."""
        if not allow:
            self.tracker.update([], (1, 1), t, ())
            return GestureResult(), None
        h, w = img_bgr.shape[:2]
        small, k = img_bgr, 1.0
        if self.detect_width and w > self.detect_width:
            k = w / self.detect_width
            small = cv2.resize(img_bgr, (self.detect_width, int(round(h / k))), interpolation=cv2.INTER_AREA)
        hands = self.hands(small, t)
        for hd in hands:
            hd.landmarks = [(x * k, y * k) for x, y in hd.landmarks]
        g = self.tracker.update(hands, (w, h), t, allow)
        path = None
        if g.photo:
            os.makedirs(self.photo_dir, exist_ok=True)
            now = time.time()
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int((now % 1) * 1000):03d}"
            path = os.path.join(self.photo_dir, f"photo_{stamp}.jpg")
            cv2.imwrite(path, img_bgr)
            self._flash_until = t + 0.25
            self._msg_until, self._msg = t + 2.0, f"photo saved: {path}"
        return g, path

    def overlay(self, img, g, t: float):
        flash = max(0.0, (self._flash_until - t) / 0.25)
        draw_gestures(img, g, flash, self._msg if t < self._msg_until else "")
