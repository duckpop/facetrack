"""Recognise a face again with OpenCV's SFace model, so follow mode knows its person.

SFace turns an aligned face into 128 numbers that stay close together for one person and
far apart for different people.  They are kept in memory only, never saved.  Needs YuNet's
eye/nose/mouth points and the SFace model (~37 MB): ``facetrack-download-models``.
Without them follow mode uses clothes colours alone.
"""

from __future__ import annotations

import math
from functools import cached_property
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .appearance import add_signatures
from .models import SFACE, find_model
from .types import Detection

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
    """What follow mode recognises its person by, for each frame."""

    def __init__(self, log=print, clothes_only: bool = False):
        self.log = log
        if clothes_only:
            self.net = None

    @cached_property
    def net(self):
        """The model, loaded the first time it is needed (None if it can't be)."""
        try:
            return cv2.FaceRecognizerSF.create(find_model(SFACE), "")
        except (FileNotFoundError, AttributeError, cv2.error) as e:
            self.log(f"face recognition off, follow mode uses clothes colours only ({e})")
            return None

    def on(self, img_bgr, detections: List[Detection]):
        """Adds the clothes colours to the detections.  Returns a function for the pipeline:
        landmarks -> face signature, or None if the face can't be judged (None without the model)."""
        add_signatures(img_bgr, detections)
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
