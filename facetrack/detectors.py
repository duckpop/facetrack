"""OpenCV-based detectors.  Each one is a callable: ``detect(image_bgr) -> List[Detection]``.

* YuNet  (recommended): fast DNN face detector shipped with OpenCV >= 4.8 as
  ``cv2.FaceDetectorYN``; gives 5 landmarks (eyes, nose, mouth corners), which
  enables the inter-pupillary-distance method.  Needs the small ONNX model
  (~230 kB): ``python -m facetrack.cli.download_models``.
* Haar   : bundled with OpenCV, no download, no landmarks, more false positives.
* HOG    : OpenCV's built-in people detector; adds person boxes so the
  body-height distance method works.  Slow-ish and only for upright full bodies.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2

from .models import YUNET, find_model
from .types import BBox, Detection


def shrink(img, width: int) -> Tuple[object, float]:
    """(img at most ``width`` wide (0 = as it is), how many times smaller it became)."""
    h, w = img.shape[:2]
    if not width or w <= width:
        return img, 1.0
    k = w / width
    return cv2.resize(img, (width, int(round(h / k))), interpolation=cv2.INTER_AREA), k


class YuNetFaceDetector:
    face_box_aspect = 1.25   # typical box height / width (used for the face_height method)

    def __init__(self, model_path: Optional[str] = None):
        self.net = cv2.FaceDetectorYN.create(find_model(YUNET, model_path), "", (320, 320), 0.6, 0.3, 5000)
        self._size = None

    def __call__(self, img) -> List[Detection]:
        h, w = img.shape[:2]
        if self._size != (w, h):
            self.net.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self.net.detect(img)
        out = []
        if faces is None:
            return out
        for f in faces:
            x, y, bw, bh = (float(v) for v in f[:4])
            lm = {
                # YuNet order: right eye, left eye, nose tip, right mouth, left mouth
                "right_eye": (float(f[4]), float(f[5])),
                "left_eye": (float(f[6]), float(f[7])),
                "nose": (float(f[8]), float(f[9])),
                "mouth_right": (float(f[10]), float(f[11])),
                "mouth_left": (float(f[12]), float(f[13])),
            }
            out.append(Detection(BBox(x, y, bw, bh), float(f[14]), "face", lm))
        return out


class HaarFaceDetector:
    face_box_aspect = 1.0

    def __init__(self):
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("this OpenCV build has no Haar cascades (removed in OpenCV 5): "
                               "pip install 'opencv-python<5' or use the YuNet detector")
        name = "haarcascade_frontalface_default.xml"
        dirs = [getattr(getattr(cv2, "data", None), "haarcascades", ""),   # pip opencv-python
                "/usr/share/opencv4/haarcascades", "/usr/share/opencv/haarcascades",  # Ubuntu python3-opencv
                "/usr/local/share/opencv4/haarcascades"]
        path = next((os.path.join(d, name) for d in dirs if d and os.path.exists(os.path.join(d, name))), None)
        if path is None:
            raise RuntimeError("Haar cascade file not found (Ubuntu: sudo apt install opencv-data)")
        self.cc = cv2.CascadeClassifier(path)

    def __call__(self, img) -> List[Detection]:
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        rects = self.cc.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        # Box sizes differ between detectors; tune DistanceConfig.face_width_m per detector.
        return [Detection(BBox(float(x), float(y), float(w), float(h)), 0.9, "face")
                for (x, y, w, h) in rects]


class HogPersonDetector:
    def __init__(self):
        if not hasattr(cv2, "HOGDescriptor"):
            raise RuntimeError("this OpenCV build has no HOG people detector (removed in OpenCV 5): "
                               "pip install 'opencv-python<5'")
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def __call__(self, img) -> List[Detection]:
        h, w = img.shape[:2]
        s = min(1.0, 640 / w)
        small = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
        rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        out = []
        for (x, y, bw, bh), wt in zip(rects, weights):
            out.append(Detection(BBox(x / s, y / s, bw / s, bh / s),
                                 float(min(1.0, max(0.0, wt / 2.0))), "person"))
        return out


class FacesAndPersons:
    def __init__(self, face, person):
        self.face, self.person = face, person
        self.face_box_aspect = face.face_box_aspect

    def __call__(self, img) -> List[Detection]:
        return self.face(img) + self.person(img)


def make_detector(name: str = "auto", persons: bool = False, yunet_model: Optional[str] = None):
    """name: auto | yunet | haar.  persons=True adds the HOG body detector."""
    face = None
    if name in ("auto", "yunet"):
        try:
            face = YuNetFaceDetector(yunet_model)
        except (FileNotFoundError, AttributeError, RuntimeError, cv2.error) as e:
            if name == "yunet":
                raise
            print(f"[facetrack] YuNet unavailable ({e}); falling back to Haar (no eye landmarks).")
    if face is None:
        face = HaarFaceDetector()
    return FacesAndPersons(face, HogPersonDetector()) if persons else face
