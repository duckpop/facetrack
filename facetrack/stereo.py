"""Real distance from two cameras side by side (about 20 cm apart).

A point that both cameras see lands further left in the right camera's picture than in the
left one's.  That shift (the disparity) and the gap between the cameras (the baseline) give
the distance by triangulation:

    depth Z = f * baseline / disparity

Nothing is assumed about how big the person is.  What it does need is the exact position of
one camera relative to the other, which ``facetrack-calibrate --right-source`` measures.

The face is detected in the LEFT image only.  Its patch is then looked for along the same row
of the right image, to a fraction of a pixel, and matched back the other way as a check.
All angles stay relative to the left camera.

    stereo = StereoDepth(StereoRig.load("stereo.json").scaled(w, h))
    res = pipe.process(detections, t, depth=stereo.on(left_img, right_img))
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Optional, Tuple

import cv2
import numpy as np

from .camera import CameraModel
from .pipeline import Depth
from .types import BBox, DistanceEstimate

MIN_FACE_PX = 12         # smaller patches have too little detail to match
PATCH_PX = 96            # bigger patches are shrunk to about this: near faces shift by hundreds of pixels
MIN_MATCH = 0.70         # correlation (-1..1) the two patches need
MIN_LEAD = 0.08          # and how far it must be ahead of the next best place
BACK_PX = 1.5            # matching back must return this close to the start
ROW_SLACK = 4            # rows searched above and below, for a rig that has moved a little
GUESS_RANGE = 2.5        # look between guess / 2.5 and guess * 2.5
NEAREST_M = 0.3
SIGMA_PX = 0.5           # 1-sigma disparity error: matching + calibration
SIGMA_BASELINE = 0.01


@dataclass(frozen=True)
class StereoRig:
    """Two calibrated cameras.  A point p in the left camera's frame is R*p + T in the right's."""

    left: CameraModel
    right: CameraModel
    R: Tuple[float, ...]     # 3x3, row by row
    T: Tuple[float, ...]     # metres; about (-0.20, 0, 0) for a right camera 20 cm to the right

    def __post_init__(self):
        x, y, z = self.T
        if x > 0 and x > math.hypot(y, z):
            raise ValueError("the left and right cameras are swapped: exchange the two sources")
        if -x <= math.hypot(y, z):
            raise ValueError(f"the cameras must be side by side, but T = {self.T}")

    @property
    def baseline_m(self) -> float:
        return math.hypot(*self.T)

    def scaled(self, w: int, h: int) -> "StereoRig":
        if abs(w / h - self.left.width / self.left.height) > 0.01:
            raise ValueError(f"calibrated at {self.left.width}x{self.left.height}, but the cameras give {w}x{h}, "
                             "which is another shape: use the calibrated size or calibrate again")
        return replace(self, left=self.left.scaled(w, h), right=self.right.scaled(w, h))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "StereoRig":
        with open(path) as f:
            d = json.load(f)
        if "left" not in d:
            raise ValueError(f"{path} is not a two-camera calibration (facetrack-calibrate --right-source)")
        cams = [CameraModel(**{**d[k], "dist": tuple(d[k]["dist"])}) for k in ("left", "right")]
        return cls(*cams, tuple(d["R"]), tuple(d["T"]))


class StereoDepth:
    def __init__(self, rig: StereoRig, log=print):
        self.rig, self.log = rig, log
        self.size = (rig.left.width, rig.left.height)
        R, T = np.array(rig.R, float).reshape(3, 3), np.array(rig.T, float)
        self.kl, self.dl = _matrices(rig.left)
        kr, dr = _matrices(rig.right)
        # "rectified" pictures: as if the cameras pointed exactly the same way, so a point is on
        # the same row in both.  Only the strips that are searched are ever computed.
        self.Rl, Rr, self.P, Pr, *_ = cv2.stereoRectify(self.kl, self.dl, kr, dr, self.size, R, T)
        self.fB = -Pr[0, 3]
        self.maps = [cv2.initUndistortRectifyMap(k, d, r, p, self.size, cv2.CV_32FC1)
                     for k, d, r, p in ((self.kl, self.dl, self.Rl, self.P), (kr, dr, Rr, Pr))]
        self._rows = []          # row errors of the last matches: the rig's health
        self._warned = False

    def on(self, left, right) -> Depth:
        """The distance measurement for one pair of pictures."""
        if left.shape[1::-1] != self.size or right.shape[1::-1] != self.size:
            raise ValueError(f"both cameras must give {self.size[0]}x{self.size[1]} pictures, got "
                             f"{left.shape[1]}x{left.shape[0]} and {right.shape[1]}x{right.shape[0]}")
        return lambda box, guess_m=None: self._measure(left, right, box, guess_m)

    def _strip(self, img, cam: int, x0: int, y0: int, x1: int, y1: int, s: int):
        """Part of the rectified picture, s times smaller."""
        mx, my = (m[y0:y1, x0:x1] for m in self.maps[cam])
        a = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        if a.ndim == 3:
            a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        return a if s == 1 else cv2.resize(a, ((x1 - x0) // s, (y1 - y0) // s), interpolation=cv2.INTER_AREA)

    def _measure(self, left, right, box: BBox, guess_m: Optional[float]) -> Optional[DistanceEstimate]:
        w, h = self.size
        corners = np.array([[[box.x, box.y]], [[box.x2, box.y]], [[box.x, box.y2]], [[box.x2, box.y2]]], np.float64)
        pts = cv2.undistortPoints(corners, self.kl, self.dl, R=self.Rl, P=self.P)[:, 0]
        (ax, ay), (bx, by) = pts.min(0), pts.max(0)
        # the middle of the box: its edges are mostly background, which is at another distance
        cx, cy, pw, ph = (ax + bx) / 2, (ay + by) / 2, 0.7 * (bx - ax), 0.8 * (by - ay)
        if min(pw, ph) < 0.7 * MIN_FACE_PX:
            return None
        s = max(1, int(max(pw, ph) / PATCH_PX))
        tw, th = (max(4, int(v / s)) * s for v in (pw, ph))
        x0, y0 = int(round(cx - tw / 2)), int(round(cy - th / 2))
        near = max(NEAREST_M, guess_m / GUESS_RANGE) if guess_m else NEAREST_M
        dmax = int(self.fB / near)
        dmin = int(self.fB / (guess_m * GUESS_RANGE)) if guess_m else 0
        pad = ROW_SLACK * s
        rx1 = min(w, x0 + tw - dmin + 2 * s)
        rx0 = max(0, x0 - dmax - 2 * s)
        rx1 -= (rx1 - rx0) % s
        if x0 < 0 or y0 - pad < 0 or x0 + tw > w or y0 + th + pad > h or rx1 - rx0 < tw + 2 * s:
            return None
        patch = self._strip(left, 0, x0, y0, x0 + tw, y0 + th, s)
        found = _find(patch, self._strip(right, 1, rx0, y0 - pad, rx1, y0 + th + pad, s))
        if found is None:
            return None
        fx, fy = found
        # and back: the patch found on the right must lead to the same place on the left.  This fails
        # when the person is hidden from one camera.
        ix, iy = rx0 + int(round(fx)) * s, y0 - pad + int(round(fy)) * s
        bx0 = max(0, ix + dmin - 2 * s)
        bx1 = min(w, ix + dmax + tw + 2 * s)
        bx1 -= (bx1 - bx0) % s
        back = _find(self._strip(right, 1, ix, iy, ix + tw, iy + th, s),
                     self._strip(left, 0, bx0, y0 - pad, bx1, y0 + th + pad, s))
        if back is None or abs((bx0 + back[0] * s - x0) - (ix - rx0 - fx * s)) > BACK_PX * s:
            return None
        d = x0 - (rx0 + fx * s)
        if d <= 0:
            return None
        self._check_rows((fy - ROW_SLACK) * s)
        z = self.fB / d
        f = self.P[0, 0]
        slant = z * math.sqrt(1 + ((cx - self.P[0, 2]) / f) ** 2 + ((cy - self.P[1, 2]) / f) ** 2)
        return DistanceEstimate("stereo", slant, math.hypot(SIGMA_PX * s / d, SIGMA_BASELINE))

    def _check_rows(self, dy: float) -> None:
        """Matches should be on the same row.  If they no longer are, a camera has moved."""
        self._rows = self._rows[-49:] + [dy]
        if not self._warned and len(self._rows) == 50 and abs(float(np.median(self._rows))) > 1.5:
            self._warned = True
            self.log("the two cameras no longer line up (one has moved?): distances may be wrong, "
                     "run facetrack-calibrate again")


def _matrices(c: CameraModel):
    return np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1.0]]), np.array(c.dist or (0.0,) * 5, float)


def _find(patch, area) -> Optional[Tuple[float, float]]:
    """Where in ``area`` the patch is (x to a fraction of a pixel), or None if that isn't clear."""
    if patch.shape[0] > area.shape[0] or patch.shape[1] > area.shape[1]:
        return None
    m = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(m)
    if not best >= MIN_MATCH or not 0 < x < m.shape[1] - 1:   # at the edge the real peak may be outside
        return None
    around = patch.shape[1] // 2
    rest = np.concatenate([m[:, :max(0, x - around)], m[:, x + around + 1:]], axis=1)
    if rest.size and best - float(rest.max()) < MIN_LEAD:
        return None
    a, b, c = (float(v) for v in m[y, x - 1:x + 2])
    curve = a - 2 * b + c
    return x + (0.5 * (a - c) / curve if curve < 0 else 0.0), float(y)
