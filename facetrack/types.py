"""Plain data types shared by every part of facetrack.

Pure Python, no third-party imports, so the core runs anywhere Python does
(laptop, Raspberry Pi, ROS 2 node, even MicroPython with small tweaks).

Conventions
-----------
* Pixel coordinates: origin at the top-left of the image, +x right, +y down.
* BBox is stored as top-left (x, y) plus width/height, in pixels.
* Angles are in degrees.  yaw > 0 means "turn right", pitch > 0 means "tilt up".
* Distances are in metres.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class BBox:
    x: float
    y: float
    w: float
    h: float

    @classmethod
    def from_center(cls, cx: float, cy: float, w: float, h: float) -> "BBox":
        return cls(cx - w / 2.0, cy - h / 2.0, w, h)

    @classmethod
    def from_corners(cls, x1: float, y1: float, x2: float, y2: float) -> "BBox":
        return cls(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))

    @property
    def center(self) -> Point:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def contains(self, p: Point) -> bool:
        return self.x <= p[0] <= self.x2 and self.y <= p[1] <= self.y2

    def iou(self, other: "BBox") -> float:
        ix = max(0.0, min(self.x2, other.x2) - max(self.x, other.x))
        iy = max(0.0, min(self.y2, other.y2) - max(self.y, other.y))
        inter = ix * iy
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def union(self, other: "BBox") -> "BBox":
        return BBox.from_corners(
            min(self.x, other.x), min(self.y, other.y),
            max(self.x2, other.x2), max(self.y2, other.y2),
        )

    def scaled(self, sx: float, sy: float) -> "BBox":
        return BBox(self.x * sx, self.y * sy, self.w * sx, self.h * sy)


# Landmark names understood by the distance/centre code.  Detectors should map
# their own outputs onto these names (left/right are from the *person's* view
# for YuNet/COCO; the code only uses the distance between the two eyes so the
# handedness does not matter).
LANDMARK_NAMES = (
    "left_eye", "right_eye", "nose", "mouth_left", "mouth_right",
    "left_ear", "right_ear",
)


@dataclass
class Detection:
    """One thing a detector found in a frame.

    label: "face" or "person".  A person detection may carry landmarks (e.g.
    from a pose model) from which a face is derived.
    """

    bbox: BBox
    score: float = 1.0
    label: str = "face"
    landmarks: Dict[str, Point] = field(default_factory=dict)
    # Optional appearance signature (normalised colour histogram of the clothes, see
    # appearance.py).  Lets follow mode recognise its person again after losing them.
    appearance: Optional[Tuple[float, ...]] = None


@dataclass
class DistanceEstimate:
    method: str          # "face_width", "ipd", "body_height", "face_height", ...
    distance_m: float    # slant range from the camera to the face, metres
    rel_sigma: float     # 1-sigma relative uncertainty assumed for this method


@dataclass
class Aim:
    """Where something is in the image and how to turn the camera to centre it."""

    center_px: Point
    offset_px: Point          # (dx, dy) from the image's principal point; +x right, +y down
    offset_norm: Point        # offset divided by half the image size -> roughly -1..1
    yaw_deg: float            # + = turn right
    pitch_deg: float          # + = tilt up
    direction: str            # human readable, e.g. "right 12.3°, up 4.0°"


@dataclass
class FaceResult:
    track_id: int
    bbox: BBox
    score: float
    aim: Aim
    distances: List[DistanceEstimate]     # every individual cue that worked
    distance_m: Optional[float]           # best overall estimate: methods 1 + 2 (+ rangefinder) combined
    distance_size_m: Optional[float] = None    # METHOD 1: all body-size cues fused
    distance_ground_m: Optional[float] = None  # METHOD 2: ground-plane geometry (height + tilt)
    distance_range_m: Optional[float] = None   # optional rangefinder reading, if on target
    ground_distance_m: Optional[float] = None  # horizontal distance to the person's feet (method 2)
    derived_from_person: bool = False     # True if the face box was guessed from a body box
    person_bbox: Optional[BBox] = None
    landmarks: Dict[str, Point] = field(default_factory=dict)


@dataclass
class GroupResult:
    count: int
    bbox: BBox                 # union of all face boxes
    aim: Aim                   # aim at the centre of the box around all faces
    distance_m: Optional[float]  # mean of the fused face distances


@dataclass
class FrameResult:
    timestamp: float
    image_size: Tuple[int, int]
    faces: List[FaceResult]
    group: Optional[GroupResult]
    target: Optional[Aim]            # the aim the controller should follow
    target_kind: str                 # "none", "face:<id>", "face:<id>+finger", "group", "lost"
    target_distance_m: Optional[float]
    target_distance_size_m: Optional[float] = None     # method 1 for the target
    target_distance_ground_m: Optional[float] = None   # method 2 for the target
    finger: Optional[Aim] = None                       # tip of a pointing finger (tripod mode), if any
    mode: str = "tripod"                               # follow | tripod | group
    target_bbox: Optional[BBox] = None                 # the box being centred
    search_dir: int = 0                                # follow mode, target lost: +1 turn right, -1 left

    def to_dict(self) -> dict:
        return asdict(self)
