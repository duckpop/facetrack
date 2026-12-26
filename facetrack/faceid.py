"""Recognise a face again with OpenCV's SFace model, so follow mode knows its person.

SFace turns an aligned face into 128 numbers that stay close together for one person and
far apart for different people.  They are kept in memory only, never saved.  Needs YuNet's
eye/nose/mouth points and the SFace model (~37 MB): ``facetrack-download-models``.
Without them follow mode uses clothes colours alone.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import cv2
import numpy as np

from .hands import DEFAULT_MODEL_DIR

SFACE_FILE = "face_recognition_sface_2021dec.onnx"
SFACE_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_recognition_sface/" + SFACE_FILE)

POINTS = ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")   # the order SFace expects
MIN_EYE_PX = 10.0   # eyes closer together than this: too few pixels to tell people apart


def clear_view(lm: dict) -> bool:
    """Big enough, and not in profile (the nose sits between the eyes)."""
    if any(k not in lm for k in POINTS):
        return False
    r, l, n = lm["right_eye"], lm["left_eye"], lm["nose"]
    eyes = math.dist(r, l)
    if eyes < MIN_EYE_PX:
        return False
    along = ((n[0] - r[0]) * (l[0] - r[0]) + (n[1] - r[1]) * (l[1] - r[1])) / (eyes * eyes)
    return 0.15 < along < 0.85


class FaceId:
    """``on(frame)`` gives the pipeline a function: landmarks -> face signature, or None if the
    face can't be judged.  The model is loaded the first time it is needed."""

    def __init__(self, log=print):
        self.log = log
        self.net = None
        self.tried = False

    def _load(self) -> None:
        self.tried = True
        path = os.path.join(DEFAULT_MODEL_DIR, SFACE_FILE)
        try:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} not found, run the download_models tool")
            self.net = cv2.FaceRecognizerSF.create(path, "")
        except (FileNotFoundError, AttributeError, cv2.error) as e:
            self.log(f"face recognition off, follow mode uses clothes colours only ({e})")

    def on(self, img_bgr):
        if not self.tried:
            self._load()
        if self.net is None:
            return None
        return lambda landmarks: self.signature(img_bgr, landmarks)

    def signature(self, img_bgr, lm: dict) -> Optional[Tuple[float, ...]]:
        if not clear_view(lm):
            return None
        row = np.zeros((1, 15), np.float32)   # a YuNet result row; only the points are used
        row[0, 4:14] = [v for k in POINTS for v in lm[k]]
        v = self.net.feature(self.net.alignCrop(img_bgr, row)).ravel()
        return tuple(float(x) for x in v / np.linalg.norm(v))
