"""OpenCV-based detectors for laptop testing.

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
from typing import List, Optional

import cv2

from ..types import BBox, Detection

DEFAULT_MODEL_DIR = os.path.join(os.path.expanduser("~"), ".cache", "facetrack")
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/" + YUNET_FILE)


class YuNetFaceDetector:
    face_box_aspect = 1.25   # typical box height / width (used for the face_height method)
    def __init__(self, model_path: Optional[str] = None, score: float = 0.6, nms: float = 0.3):
        model_path = model_path or os.path.join(DEFAULT_MODEL_DIR, YUNET_FILE)
        if not os.path.exists(model_path) or os.path.getsize(model_path) < 10000:
            raise FileNotFoundError(
                f"YuNet model not found at {model_path}. Run: python -m facetrack.cli.download_models")
        self.net = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score, nms, 5000)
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
    def __init__(self, min_size: int = 30):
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
        self.min_size = min_size

    def __call__(self, img) -> List[Detection]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        gray = cv2.equalizeHist(gray)
        rects = self.cc.detectMultiScale(gray, 1.1, 5, minSize=(self.min_size, self.min_size))
        # Box sizes differ between detectors; tune DistanceConfig.face_width_m per detector.
        return [Detection(BBox(float(x), float(y), float(w), float(h)), 0.9, "face")
                for (x, y, w, h) in rects]


class HogPersonDetector:
    def __init__(self, max_width: int = 640):
        if not hasattr(cv2, "HOGDescriptor"):
            raise RuntimeError("this OpenCV build has no HOG people detector (removed in OpenCV 5): "
                               "pip install 'opencv-python<5'")
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.max_width = max_width

    def __call__(self, img) -> List[Detection]:
        h, w = img.shape[:2]
        s = min(1.0, self.max_width / w)
        small = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
        rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        out = []
        for (x, y, bw, bh), wt in zip(rects, weights):
            out.append(Detection(BBox(x / s, y / s, bw / s, bh / s),
                                 float(min(1.0, max(0.0, wt / 2.0))), "person"))
        return out


class Combined:
    def __init__(self, *dets):
        self.dets = dets
        self.face_box_aspect = getattr(dets[0], "face_box_aspect", None)

    def __call__(self, img) -> List[Detection]:
        out: List[Detection] = []
        for d in self.dets:
            out.extend(d(img))
        return out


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
    return Combined(face, HogPersonDetector()) if persons else face
