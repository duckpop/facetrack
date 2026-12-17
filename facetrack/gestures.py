"""Hand gestures from 21 hand landmarks (MediaPipe layout).  Pure Python.

* pointing:  index finger straight, middle/ring/pinky curled.  The fingertip
             becomes an extra target point: in tripod mode the camera centres
             the box around the person *and* the fingertip (see pipeline.py).
* open palm: all four fingers straight (or the model's "Open_Palm" label).
             Held for ``hold_s`` seconds -> take a photo (once per palm, with a cooldown).

Landmark indices: 0 wrist; thumb 1-4; index 5 (knuckle) 6 7 8 (tip);
middle 9-12; ring 13-16; pinky 17-20.  Coordinates in pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .types import Point

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


@dataclass
class Hand:
    landmarks: List[Point]          # 21 (x, y) pixels
    handedness: str = ""            # "Left" / "Right" as reported by the model
    label: str = ""                 # model's gesture label, e.g. "Open_Palm", "Pointing_Up", "None"
    score: float = 1.0


@dataclass
class GestureConfig:
    hold_s: float = 0.6             # open palm must be held this long to take a photo
    cooldown_s: float = 3.0         # minimum time between photos
    point_frames: int = 3           # pointing must be seen this many frames in a row
    smooth: float = 0.5             # EMA for the fingertip position (1 = none)


@dataclass
class GestureResult:
    hands: List[Hand] = field(default_factory=list)
    gestures: List[str] = field(default_factory=list)   # per hand: "point", "open_palm" or ""
    pointing: bool = False
    finger_px: Optional[Point] = None                    # smoothed tip of the pointing index finger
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


class GestureTracker:
    def __init__(self, cfg: Optional[GestureConfig] = None):
        self.cfg = cfg or GestureConfig()
        self._point_count = 0
        self._spot: Optional[Point] = None
        self._palm_since: Optional[float] = None
        self._palm_fired = False
        self._last_photo = -1e9

    def update(self, hands: List[Hand], size: Tuple[int, int], t: float,
               allow: Sequence[str] = ("point", "photo")) -> GestureResult:
        """allow: which gestures are active ("point", "photo"); depends on the flight mode."""
        cfg, (w, h) = self.cfg, size
        res = GestureResult(hands=hands, gestures=[classify(hd) for hd in hands])

        # ---- pointing (first pointing hand wins)
        idx = None
        if "point" in allow:
            idx = next((i for i, g in enumerate(res.gestures) if g == "point"), None)
        self._point_count = self._point_count + 1 if idx is not None else 0
        if idx is not None and self._point_count >= cfg.point_frames:
            tip = hands[idx].landmarks[8]
            tip = (min(max(tip[0], 0.0), w - 1.0), min(max(tip[1], 0.0), h - 1.0))
            a = cfg.smooth
            self._spot = tip if self._spot is None else (a * tip[0] + (1 - a) * self._spot[0],
                                                         a * tip[1] + (1 - a) * self._spot[1])
            res.pointing = True
            res.finger_px = self._spot
        if not res.pointing:
            self._spot = None

        # ---- open palm -> photo
        if "photo" in allow and "open_palm" in res.gestures:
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
