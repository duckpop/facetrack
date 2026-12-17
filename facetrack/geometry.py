"""Pixel -> direction maths and distance estimation.  Pure Python.

Angles
------
For a pixel (u, v) we build the (undistorted) camera ray d = (x, y, 1) and
report the angles a yaw-then-pitch gimbal (or a drone yawing, then a camera
tilting) must rotate so that ray lands on the optical axis:

    yaw   = atan2(x, 1)                 (+ = turn right)
    pitch = atan2(-y, sqrt(x^2 + 1))    (+ = tilt up)

This is exact for a yaw-then-pitch mount, not the small-angle approximation
``offset_px / f``, so it stays correct near the edges of wide lenses.

Distance
--------
All methods use the *angular size* of something whose real size we assume:

    D = S / (2 * tan(theta / 2))

where theta is the angle between the camera rays through the two ends of the
feature.  Unlike ``f * S / size_px`` this gives the slant range directly and
does not overestimate off-centre faces.

Methods (each with an assumed 1-sigma relative error used for fusion):
* face_width   - detector face box width vs. average adult face width
* face_height  - detector face box height (fallback, worse: boxes vary a lot)
* ipd          - distance between eye centres vs. average inter-pupillary distance
* body_height  - person box height vs. average standing height (full body only)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .camera import CameraModel
from .types import Aim, BBox, DistanceEstimate, Point


@dataclass
class DistanceConfig:
    # Width of a *detector* face box on an adult.  Bizygomatic breadth averages
    # ~0.14 m; face detector boxes are usually a little wider.  Tune per detector
    # with cli/calibrate.py --known-distance.
    face_width_m: float = 0.150
    face_height_m: float = 0.200     # box height chin->brow, very detector dependent
    ipd_m: float = 0.063             # adult mean inter-pupillary distance (~0.054-0.074)
    person_height_m: float = 1.70    # standing adult, full body in frame
    # Assumed relative 1-sigma errors, used to weight the fused estimate.
    sigma_face_width: float = 0.15
    sigma_face_height: float = 0.25
    sigma_ipd: float = 0.12
    sigma_body_height: float = 0.15
    min_px: float = 4.0              # ignore features smaller than this (too noisy)


def angular_size_distance(real_size_m: float, theta_rad: float) -> Optional[float]:
    if theta_rad <= 0:
        return None
    return real_size_m / (2.0 * math.tan(theta_rad / 2.0))


def aim_at(cam: CameraModel, p: Point) -> Aim:
    u, v = p
    x, y = cam.undistort_point(u, v)
    yaw = math.degrees(math.atan2(x, 1.0))
    pitch = math.degrees(math.atan2(-y, math.sqrt(x * x + 1.0)))
    dx, dy = u - cam.cx, v - cam.cy
    return Aim(
        center_px=(u, v),
        offset_px=(dx, dy),
        offset_norm=(dx / (cam.width / 2.0), dy / (cam.height / 2.0)),
        yaw_deg=yaw,
        pitch_deg=pitch,
        direction=describe(yaw, pitch),
    )


def describe(yaw_deg: float, pitch_deg: float, deadband_deg: float = 1.0) -> str:
    parts = []
    if abs(yaw_deg) >= deadband_deg:
        parts.append(f"{'right' if yaw_deg > 0 else 'left'} {abs(yaw_deg):.1f}°")
    if abs(pitch_deg) >= deadband_deg:
        parts.append(f"{'up' if pitch_deg > 0 else 'down'} {abs(pitch_deg):.1f}°")
    return ", ".join(parts) if parts else "centered"


def _span(cam: CameraModel, a: Point, b: Point) -> float:
    return cam.angle_between(a, b)


def estimate_distances(
    cam: CameraModel,
    face: Optional[BBox],
    landmarks: Dict[str, Point],
    person: Optional[BBox],
    cfg: DistanceConfig,
    face_is_guess: bool = False,
) -> List[DistanceEstimate]:
    out: List[DistanceEstimate] = []
    if face is not None and not face_is_guess:
        cx, cy = face.center
        if face.w >= cfg.min_px:
            d = angular_size_distance(cfg.face_width_m, _span(cam, (face.x, cy), (face.x2, cy)))
            if d:
                out.append(DistanceEstimate("face_width", d, cfg.sigma_face_width))
        if face.h >= cfg.min_px:
            d = angular_size_distance(cfg.face_height_m, _span(cam, (cx, face.y), (cx, face.y2)))
            if d:
                out.append(DistanceEstimate("face_height", d, cfg.sigma_face_height))
    le, re = landmarks.get("left_eye"), landmarks.get("right_eye")
    if le and re and math.dist(le, re) >= cfg.min_px:
        d = angular_size_distance(cfg.ipd_m, _span(cam, le, re))
        if d:
            out.append(DistanceEstimate("ipd", d, cfg.sigma_ipd))
    if person is not None and person.h >= cfg.min_px:
        # Only trust body height if the box isn't clipped by the image border.
        clipped = person.y <= 1 or person.y2 >= cam.height - 1
        if not clipped:
            pcx = person.center[0]
            d = angular_size_distance(cfg.person_height_m, _span(cam, (pcx, person.y), (pcx, person.y2)))
            if d:
                out.append(DistanceEstimate("body_height", d, cfg.sigma_body_height))
    return out


def fuse(estimates: Sequence[DistanceEstimate]) -> Optional[float]:
    """Inverse-variance weighted mean (variance = (rel_sigma * D)^2)."""
    num = den = 0.0
    for e in estimates:
        var = (e.rel_sigma * e.distance_m) ** 2
        if var <= 0:
            continue
        num += e.distance_m / var
        den += 1.0 / var
    return num / den if den else None


def pick_two(estimates: Sequence[DistanceEstimate]) -> List[DistanceEstimate]:
    """The two most trustworthy methods available (what the user asked for)."""
    return sorted(estimates, key=lambda e: e.rel_sigma)[:2]
