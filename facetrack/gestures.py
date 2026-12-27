"""Hand gestures from 21 hand landmarks (MediaPipe layout).  Pure Python.

* pointing:  index finger straight, middle/ring/pinky curled.  The fingertip
             becomes an extra target point: in tripod mode the camera centres
             the box around the person *and* the fingertip (see pipeline.py).
* open palm: all four fingers straight (or the model's "Open_Palm" label) -> take a photo.
* fist:      held upright -> tripod mode, or group mode when several people are in view.
* thumbs up: follow the person who shows it.
* two fingers: index and middle straight (victory sign) -> start or stop a video.

All but pointing must be held for ``HOLD_S`` seconds, and fire once until the hand changes.

Landmark indices: 0 wrist; thumb 1-4; index 5 (knuckle) 6 7 8 (tip);
middle 9-12; ring 13-16; pinky 17-20.  Coordinates in pixels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import dist
from typing import Dict, List, Optional, Sequence, Tuple

from .types import Point

# held gesture -> what it does, most important first (a fist beats everything else in view)
HOLD = {"fist": "fist", "thumbs_up": "follow", "two_fingers": "video", "open_palm": "photo"}

FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))   # index, middle, ring, pinky


@dataclass
class Hand:
    landmarks: List[Point]          # 21 (x, y) pixels
    label: str = ""                 # model's gesture label, e.g. "Open_Palm", "Pointing_Up", "None"


HOLD_S = 0.6         # a gesture must be held this long to count
GRACE_S = 0.3        # a held gesture may vanish this long (missed frames) without starting over
COOLDOWN_S = 3.0     # minimum time between photos, and between video starts/stops
POINT_FRAMES = 3     # pointing must be seen this many frames in a row
SMOOTH = 0.5         # EMA for the fingertip position (1 = none)


@dataclass
class GestureResult:
    hands: List[Hand] = field(default_factory=list)
    gestures: List[str] = field(default_factory=list)   # per hand: "point", one of HOLD, or ""
    finger_px: Optional[Point] = None                    # smoothed tip of the pointing index finger, if any
    fired: str = ""                                      # "fist", "follow", "video" or "photo" on the frame it happens
    fired_px: Optional[Point] = None                     # where the hand that did it is
    holding: str = ""                                    # the same names while a gesture is being held ...
    progress: float = 0.0                                # ... and how far along it is, 0..1
    active: bool = False                                 # a gesture that counts in this mode is in view
    photo: Optional[str] = None                          # path of the photo just taken, if any
    video: Optional[str] = None                          # path of the video being recorded, if any


def finger_extended(lm: Sequence[Point], finger: Sequence[int]) -> bool:
    """Straight finger: tip far from the wrist compared with the middle joint, and the
    joints roughly in a line."""
    mcp, pip, dip, tip = (lm[i] for i in finger)
    wrist = lm[0]
    if dist(wrist, tip) < dist(wrist, pip) * 1.15:
        return False
    seg = dist(mcp, pip) + dist(pip, dip) + dist(dip, tip)
    return seg > 0 and dist(mcp, tip) / seg > 0.85


def finger_curled(lm: Sequence[Point], finger: Sequence[int]) -> bool:
    mcp, pip, dip, tip = (lm[i] for i in finger)
    return dist(lm[0], tip) < dist(lm[0], pip) * 1.05 or dist(mcp, tip) < dist(mcp, pip) * 1.2


def classify(hand: Hand) -> str:
    lm = hand.landmarks
    if len(lm) < 21:
        return ""
    up = [finger_extended(lm, f) for f in FINGERS]
    curled = [finger_curled(lm, f) for f in FINGERS]
    if hand.label == "Open_Palm" or all(up):
        return "open_palm"
    if hand.label == "Pointing_Up" or (up[0] and all(curled[1:])):
        return "point"
    if hand.label == "Victory" or (all(up[:2]) and all(curled[2:])):
        return "two_fingers"
    # These two change how the drone moves, so only the model's label counts, not a guess from the joints.
    if hand.label == "Thumb_Up":
        return "thumbs_up"
    if hand.label == "Closed_Fist" and lm[9][1] < lm[0][1]:   # knuckles above the wrist: not a hanging arm
        return "fist"
    return ""


class GestureTracker:
    def __init__(self):
        self._point_count = 0
        self._spot: Optional[Point] = None
        self._since: Dict[str, float] = {}    # action -> when its gesture was first held
        self._seen: Dict[str, float] = {}     # action -> when its gesture was last in view
        self._last: Dict[str, float] = {}     # action -> when it last fired

    def update(self, hands: List[Hand], size: Tuple[int, int], t: float, allow: Sequence[str]) -> GestureResult:
        """allow: which of "point", "fist", "follow", "video", "photo" are active (see pipeline.MODE_GESTURES)."""
        w, h = size
        res = GestureResult(hands=hands, gestures=[classify(hd) for hd in hands])

        # ---- pointing (first pointing hand wins)
        hand = next((hd for hd, g in zip(hands, res.gestures) if g == "point"), None) if "point" in allow else None
        self._point_count = self._point_count + 1 if hand else 0
        res.active = hand is not None
        if hand and self._point_count >= POINT_FRAMES:
            tip = hand.landmarks[8]
            tip = (min(max(tip[0], 0.0), w - 1.0), min(max(tip[1], 0.0), h - 1.0))
            self._spot = tip if self._spot is None else (SMOOTH * tip[0] + (1 - SMOOTH) * self._spot[0],
                                                         SMOOTH * tip[1] + (1 - SMOOTH) * self._spot[1])
        else:
            self._spot = None
        res.finger_px = self._spot

        # ---- held gestures
        for gesture, action in HOLD.items():
            if action not in allow or gesture not in res.gestures:
                if action not in allow or t - self._seen.get(action, -1e9) > GRACE_S:
                    self._since.pop(action, None)
                continue
            res.active = True
            self._seen[action] = t
            since, last = self._since.setdefault(action, t), self._last.get(action, -1e9)
            if res.holding or last >= since:   # already fired: the hand must change first
                continue
            res.holding = action
            res.progress = min(1.0, (t - since) / HOLD_S)
            wait = COOLDOWN_S if action in ("photo", "video") else 0.0
            if t - since >= HOLD_S and t - last >= wait:
                res.fired, res.fired_px = action, hands[res.gestures.index(gesture)].landmarks[9]
                self._last[action] = t
        return res
