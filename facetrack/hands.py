"""Hand landmarks + gesture labels with MediaPipe's Gesture Recognizer (laptop / ROS side).

Install: ``pip install --no-deps mediapipe`` plus ``absl-py certifi "flatbuffers~=25.9"
sounddevice matplotlib`` (``--no-deps`` keeps pip from replacing your OpenCV).
Model: ``facetrack-download-models`` (or ``ros2 run facetrack_ros download_models``)
saves gesture_recognizer.task to ~/.cache/facetrack/.
"""

from __future__ import annotations

import atexit
import os
import time
from typing import List, Optional, Sequence

import cv2

from .draw import draw_gestures
from .gestures import GestureTracker, Hand
from .types import BBox

DEFAULT_MODEL_DIR = os.path.join(os.path.expanduser("~"), ".cache", "facetrack")
GESTURE_FILE = "gesture_recognizer.task"
VIDEO_FPS = 20
# Hands further than about 1.5 m are too small for the model in the whole picture, so it takes
# turns between that and a square this many face widths wide around each person.
ZOOM_FACES = 8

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
    """Hands -> gestures -> photos and videos, shared by the laptop app and the ROS 2 node."""

    def __init__(self, hands: MediaPipeHands, photo_dir: str = "~/facetrack_photos", detect_width: int = 640):
        self.hands = hands
        self.tracker = GestureTracker()
        self.photo_dir = os.path.expanduser(photo_dir)
        self.detect_width = detect_width
        self._flash_until = 0.0
        self._msg_until = 0.0
        self._msg = ""
        self._view = 0   # 0 = the whole picture, 1.. = around that person
        self._writer = self._video = None
        self._video_t0, self._video_n = 0.0, 0
        atexit.register(self.stop_video)   # a video that is never closed can't be played

    def _find_hands(self, img, t: float, people: Sequence[BBox]) -> List[Hand]:
        h, w = img.shape[:2]
        x0 = y0 = 0
        self._view %= len(people) + 1
        if self._view:
            person = people[self._view - 1]
            side, (cx, cy) = ZOOM_FACES * person.w, person.center
            if side < 0.8 * w:   # else they are near enough for the whole picture
                x0, y0 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
                img = img[y0:int(cy + side / 2), x0:int(cx + side / 2)]
        k = 1.0
        if self.detect_width and img.shape[1] > self.detect_width:
            k = img.shape[1] / self.detect_width
            img = cv2.resize(img, (self.detect_width, int(round(img.shape[0] / k))), interpolation=cv2.INTER_AREA)
        hands = self.hands(img, t)
        for hd in hands:
            hd.landmarks = [(x * k + x0, y * k + y0) for x, y in hd.landmarks]
        return hands

    def _path(self, kind: str, ext: str) -> str:
        os.makedirs(self.photo_dir, exist_ok=True)
        now = time.time()
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int((now % 1) * 1000):03d}"
        return os.path.join(self.photo_dir, f"{kind}_{stamp}.{ext}")

    def _say(self, t: float, msg: str) -> None:
        self._msg_until, self._msg = t + 2.0, msg

    def step(self, img_bgr, t: float, allow, people: Sequence[BBox] = ()):
        """Returns (GestureResult, saved photo path or None).  img_bgr is the raw frame (photos
        and videos are saved without any overlay).  allow: gestures that count right now (see
        FaceTrackPipeline.gestures_allowed).  people: faces to look for hands around."""
        h, w = img_bgr.shape[:2]
        g = self.tracker.update(self._find_hands(img_bgr, t, people), (w, h), t, allow)
        if not g.active:
            self._view += 1   # nothing here: try the next view
        path = None
        if g.fired == "photo":
            path = self._path("photo", "jpg")
            cv2.imwrite(path, img_bgr)
            self._flash_until = t + 0.25
            self._say(t, f"photo saved: {path}")
        elif g.fired == "video":
            if self._writer is None:
                self._start_video(t, (w, h))
            else:
                self._say(t, f"video saved: {self._video}")
                self.stop_video()
        if self._writer is not None:
            # repeat or skip frames so the video plays at real speed whatever the frame rate is
            due = int((t - self._video_t0) * VIDEO_FPS) + 1
            self._video_n = max(self._video_n, due - 2 * VIDEO_FPS)   # don't fill a gap over 2 s
            while self._video_n < due:
                self._writer.write(img_bgr)
                self._video_n += 1
        g.video = self._video
        return g, path

    def _start_video(self, t: float, size) -> None:
        path = self._path("video", "mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, size)
        if not writer.isOpened():
            self._say(t, f"could not record to {path}")
            return
        self._writer, self._video, self._video_t0, self._video_n = writer, path, t, 0
        self._say(t, "video started")

    def stop_video(self) -> None:
        if self._writer is not None:
            self._writer.release()
        self._writer = self._video = None

    def overlay(self, img, g, t: float):
        flash = max(0.0, (self._flash_until - t) / 0.25)
        draw_gestures(img, g, flash, self._msg if t < self._msg_until else "")
