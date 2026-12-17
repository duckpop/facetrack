"""Hand gestures from 21 hand landmarks (MediaPipe layout).  Pure Python.

* pointing:  index finger straight, middle/ring/pinky curled.  A 2D ray from the
             index knuckle through the fingertip is extended across the image.
             If it crosses a detected face/person box, that person is the pointed
             spot; otherwise the spot is ``reach`` finger-lengths past the tip.
             This is a 2D approximation: the image has no depth, so it shows the
             direction you point in the picture, not the exact 3D spot.
* open palm: all four fingers straight (or the model's "Open_Palm" label).
             Held for ``hold_s`` seconds -> take a photo (once per palm, with a cooldown).

Landmark indices: 0 wrist; thumb 1-4; index 5 (knuckle) 6 7 8 (tip);
middle 9-12; ring 13-16; pinky 17-20.  Coordinates in pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .types import BBox, Point

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


@dataclass
class Hand:
    landmarks: List[Point]          # 21 (x, y) pixels
    handedness: str = ""            # "Left" / "Right" as reported by the model
    label: str = ""                 # model's gesture label, e.g. "Open_Palm", "Pointing_Up", "None"
    score: float = 1.0


@dataclass
class GestureConfig:
    reach: float = 6.0              # how far past the fingertip (in finger lengths) when no person is hit
    hold_s: float = 0.6             # open palm must be held this long to take a photo
    cooldown_s: float = 3.0         # minimum time between photos
    point_frames: int = 3           # pointing must be seen this many frames in a row
    smooth: float = 0.4             # EMA for the pointed spot (1 = none)


@dataclass
class GestureResult:
    hands: List[Hand] = field(default_factory=list)
    gestures: List[str] = field(default_factory=list)   # per hand: "point", "open_palm" or ""
    pointing: bool = False
    ray: Optional[Tuple[Point, Point]] = None            # fingertip -> where the ray leaves the image
    pointed_px: Optional[Point] = None                   # the marked spot
    pointed_hit: Optional[int] = None                    # index of the box the ray hits, if any
    photo: bool = False                                  # True on the frame a photo should be taken
    palm_progress: float = 0.0                           # 0..1 while an open palm is being held


def _d(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def finger_extended(lm: Sequence[Point], finger: str) -> bool:
    """Straight finger: tip far from the wrist compared with the middle joint, and the
    joints roughly in a line."""
    mcp, pip, dip, tip = (lm[i] for i in FINGERS[finger])
    wrist = lm[0]
    if _d(wrist, tip) < _d(wrist, pip) * 1.15:
        return False
    seg = _d(mcp, pip) + _d(pip, dip) + _d(dip, tip)
    return seg > 0 and _d(mcp, tip) / seg > 0.85


def finger_curled(lm: Sequence[Point], finger: str) -> bool:
    mcp, pip, dip, tip = (lm[i] for i in FINGERS[finger])
    return _d(lm[0], tip) < _d(lm[0], pip) * 1.05 or _d(mcp, tip) < _d(mcp, pip) * 1.2


def classify(hand: Hand) -> str:
    lm = hand.landmarks
    if len(lm) < 21:
        return ""
    if hand.label == "Open_Palm" or all(finger_extended(lm, f) for f in FINGERS):
        return "open_palm"
    if finger_extended(lm, "index") and all(finger_curled(lm, f) for f in ("middle", "ring", "pinky")):
        return "point"
    if hand.label == "Pointing_Up":
        return "point"
    return ""


def ray_box_hit(origin: Point, d: Point, box: BBox) -> Optional[float]:
    """Distance along the ray (unit direction d) to the box, or None (slab method)."""
    tmin, tmax = 0.0, float("inf")
    for o, v, lo, hi in ((origin[0], d[0], box.x, box.x2), (origin[1], d[1], box.y, box.y2)):
        if abs(v) < 1e-9:
            if o < lo or o > hi:
                return None
            continue
        t1, t2 = (lo - o) / v, (hi - o) / v
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    return tmin if tmin <= tmax else None


def ray_exit(origin: Point, d: Point, w: int, h: int) -> Point:
    ts = []
    if d[0] > 1e-9:
        ts.append((w - 1 - origin[0]) / d[0])
    elif d[0] < -1e-9:
        ts.append(-origin[0] / d[0])
    if d[1] > 1e-9:
        ts.append((h - 1 - origin[1]) / d[1])
    elif d[1] < -1e-9:
        ts.append(-origin[1] / d[1])
    t = max(0.0, min(ts)) if ts else 0.0
    return (origin[0] + d[0] * t, origin[1] + d[1] * t)


class GestureTracker:
    def __init__(self, cfg: Optional[GestureConfig] = None):
        self.cfg = cfg or GestureConfig()
        self._point_count = 0
        self._spot: Optional[Point] = None
        self._palm_since: Optional[float] = None
        self._palm_fired = False
        self._last_photo = -1e9

    def update(self, hands: List[Hand], boxes: Sequence[BBox], size: Tuple[int, int], t: float) -> GestureResult:
        cfg, (w, h) = self.cfg, size
        res = GestureResult(hands=hands, gestures=[classify(hd) for hd in hands])

        # ---- pointing (first pointing hand wins)
        idx = next((i for i, g in enumerate(res.gestures) if g == "point"), None)
        self._point_count = self._point_count + 1 if idx is not None else 0
        if idx is not None and self._point_count >= cfg.point_frames:
            lm = hands[idx].landmarks
            base, tip = lm[5], lm[8]
            flen = _d(base, tip)
            if flen > 1e-6:
                d = ((tip[0] - base[0]) / flen, (tip[1] - base[1]) / flen)
                res.pointing = True
                res.ray = (tip, ray_exit(tip, d, w, h))
                hits = [(ray_box_hit(tip, d, b), i) for i, b in enumerate(boxes)]
                hits = [(t_, i) for t_, i in hits if t_ is not None and not boxes[i].contains(tip)]
                if hits:
                    _, res.pointed_hit = min(hits)
                    spot = boxes[res.pointed_hit].center
                else:
                    spot = (tip[0] + d[0] * cfg.reach * flen, tip[1] + d[1] * cfg.reach * flen)
                spot = (min(max(spot[0], 0.0), w - 1.0), min(max(spot[1], 0.0), h - 1.0))
                a = cfg.smooth
                self._spot = spot if self._spot is None else (a * spot[0] + (1 - a) * self._spot[0],
                                                              a * spot[1] + (1 - a) * self._spot[1])
                res.pointed_px = self._spot
        if not res.pointing:
            self._spot = None

        # ---- open palm -> photo
        if "open_palm" in res.gestures:
            if self._palm_since is None:
                self._palm_since = t
            held = t - self._palm_since
            res.palm_progress = min(1.0, held / cfg.hold_s) if cfg.hold_s > 0 else 1.0
            if held >= cfg.hold_s and not self._palm_fired and t - self._last_photo >= cfg.cooldown_s:
                res.photo = True
                self._palm_fired = True
                self._last_photo = t
        else:
            self._palm_since = None
            self._palm_fired = False   # palm must go away before the next photo
        return res
