"""Appearance signatures so follow mode can recognise its person again (OpenCV + numpy).

A signature is a small normalised colour histogram (hue x saturation) of the clothes
just below the face (or the upper half of the body box).  It is cheap enough for a
Raspberry Pi.  It tells a red jacket from a blue one; it cannot tell two people
dressed alike apart, and strong lighting changes weaken it.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .types import BBox, Detection

H_BINS, S_BINS = 12, 4


def torso_box(d: Detection) -> BBox:
    b = d.bbox
    if d.label == "face":   # below the face
        return BBox(b.center[0] - b.w, b.y2 + 0.3 * b.h, 2.0 * b.w, 1.8 * b.h)
    return BBox(b.x + 0.15 * b.w, b.y + 0.2 * b.h, 0.7 * b.w, 0.35 * b.h)


def signature(img_bgr, box: BBox) -> Optional[Tuple[float, ...]]:
    h, w = img_bgr.shape[:2]
    x1, y1 = max(0, int(box.x)), max(0, int(box.y))
    x2, y2 = min(w, int(box.x2)), min(h, int(box.y2))
    if (x2 - x1) * (y2 - y1) < 64:   # too small to tell
        return None
    hsv = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    # grey/black/white clothes have no reliable hue: put them in their own saturation bin
    hist = cv2.calcHist([hsv], [0, 1], None, [H_BINS, S_BINS], [0, 180, 0, 256]).flatten()
    return tuple(float(v) for v in np.round(hist / float(hist.sum()), 4))


def add_signatures(img_bgr, detections: List[Detection]) -> None:
    """Fill Detection.appearance for every face/person (in place)."""
    persons = [d for d in detections if d.label == "person"]
    for p in persons:
        p.appearance = signature(img_bgr, torso_box(p))
    for d in detections:
        if d.label == "face":
            owner = next((p for p in persons if p.bbox.contains(d.bbox.center)), None)
            d.appearance = owner.appearance if owner else signature(img_bgr, torso_box(d))
