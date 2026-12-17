"""Appearance signatures so follow mode can recognise its person again (OpenCV + numpy).

A signature is a small normalised colour histogram (hue x saturation) of the clothes
just below the face (or the upper half of the body box).  It is cheap enough for a
Raspberry Pi.  It tells a red jacket from a blue one; it cannot tell two people
dressed alike apart, and strong lighting changes weaken it.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from .types import BBox, Detection

H_BINS, S_BINS = 12, 4


def torso_box(face: Optional[BBox], person: Optional[BBox]) -> Optional[BBox]:
    if person is not None and person.h > 0:
        return BBox(person.x + 0.15 * person.w, person.y + 0.2 * person.h, 0.7 * person.w, 0.35 * person.h)
    if face is not None:
        return BBox(face.center[0] - 1.0 * face.w, face.y2 + 0.3 * face.h, 2.0 * face.w, 1.8 * face.h)
    return None


def signature(img_bgr, box: Optional[BBox], min_px: int = 64) -> Optional[Tuple[float, ...]]:
    import cv2
    import numpy as np
    if box is None:
        return None
    h, w = img_bgr.shape[:2]
    x1, y1 = max(0, int(box.x)), max(0, int(box.y))
    x2, y2 = min(w, int(box.x2)), min(h, int(box.y2))
    if (x2 - x1) * (y2 - y1) < min_px:
        return None
    hsv = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    # grey/black/white clothes have no reliable hue: put them in their own saturation bin
    hist = cv2.calcHist([hsv], [0, 1], None, [H_BINS, S_BINS], [0, 180, 0, 256]).flatten()
    total = float(hist.sum())
    if total <= 0:
        return None
    return tuple(float(v) for v in np.round(hist / total, 4))


def add_signatures(img_bgr, detections: List[Detection]) -> None:
    """Fill Detection.appearance for every face/person (in place)."""
    persons = [d for d in detections if d.label == "person"]
    for d in detections:
        if d.label == "face":
            owner = next((p for p in persons if p.bbox.contains(d.bbox.center)), None)
            d.appearance = signature(img_bgr, torso_box(d.bbox, owner.bbox if owner else None))
        else:
            d.appearance = signature(img_bgr, torso_box(None, d.bbox))
