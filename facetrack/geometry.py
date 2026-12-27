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

Distance: two independent methods
---------------------------------
**Method 1, body size** ("size").  Every size cue uses the *angular size* of
something whose real size we assume:

    D = S / (2 * tan(theta / 2))

where theta is the angle between the camera rays through the two ends of the
feature (slant range directly; no overestimate for off-centre faces).  All
available cues are fused (inverse-variance) into one number:
* face_width   - detector face box width vs. average adult face width
* face_height  - detector face box height
* ipd          - distance between eye centres vs. average inter-pupillary distance
* body_height  - person box height vs. average standing height (full body only)

**Method 2, ground plane** ("ground").  Uses no human-size assumption at all:
the camera's height above the ground and its tilt (from the flight controller,
or set by hand) plus the ray through the person's feet give

    ground distance G = h / tan(depression angle of the foot ray)

Without a visible full body it falls back to the face ray and an assumed face
height above the ground (1.6 m standing), which is weaker and marked
"ground_plane_face".

**Two cameras** ("stereo", optional, see stereo.py).  A real measurement: when it
is there, methods 1 and 2 are only reported, not mixed in.

**Rangefinder** (optional): a forward-facing ToF/LiDAR reading is used when the
target is inside its beam.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .camera import CameraModel
from .types import Aim, BBox, DistanceEstimate, Point


@dataclass
class DistanceConfig:
    # Width of a *detector* face box on an adult.  Bizygomatic breadth averages
    # ~0.14 m; face detector boxes are usually a little wider.  Tune per detector
    # with facetrack-webcam --known-distance.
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
    # Method 2 (ground plane)
    face_above_ground_m: float = 1.60   # standing adult; only used by the face fallback
    angle_sigma_deg: float = 1.0        # combined tilt + pixel angle error, 1-sigma
    height_rel_sigma: float = 0.08      # relative error of the camera height
    min_depression_deg: float = 2.0     # rays flatter than this hit the ground too far away to trust
    # Rangefinder
    rangefinder_beam_deg: float = 5.0   # full beam width; target must be inside it
    rangefinder_rel_sigma: float = 0.05


@dataclass
class CameraPose:
    """Where the camera is, relative to flat ground under the person.

    height_m:      camera height above the person's ground (drone altitude AGL)
    tilt_down_deg: optical axis below the horizon (0 = level, 90 = straight down)
    roll_deg:      camera roll, + = rolled right (right side down)
    """

    height_m: float
    tilt_down_deg: float = 0.0
    roll_deg: float = 0.0


def pose_from_flight_controller(
    height_m: float,
    body_pitch_deg: float = 0.0,
    body_roll_deg: float = 0.0,
    mount_tilt_down_deg: float = 0.0,
    gimbal_pitch_deg: Optional[float] = None,
) -> CameraPose:
    """Camera pose from flight-controller data.

    body_pitch_deg / body_roll_deg: MAVLink ATTITUDE (nose up +, right side down +).
    mount_tilt_down_deg: fixed camera mount angle below the airframe's nose.
    gimbal_pitch_deg: earth-frame gimbal pitch (up +) when the camera is on a
    stabilised gimbal; then airframe attitude is ignored.
    """
    if gimbal_pitch_deg is not None:
        return CameraPose(height_m, -gimbal_pitch_deg, 0.0)
    return CameraPose(height_m, mount_tilt_down_deg - body_pitch_deg, body_roll_deg)


def depression_deg(cam: CameraModel, p: Point, pose: CameraPose) -> float:
    """Angle of the ray through pixel p below the horizon, in degrees."""
    x, y = cam.undistort_point(*p)
    r = math.radians(pose.roll_deg)
    # undo roll (about the optical axis), then tilt (about the camera x axis)
    xr = x * math.cos(r) - y * math.sin(r)
    yr = x * math.sin(r) + y * math.cos(r)
    t = math.radians(pose.tilt_down_deg)
    yl = yr * math.cos(t) + math.sin(t)          # + = down
    zl = -yr * math.sin(t) + math.cos(t)
    return math.degrees(math.atan2(yl, math.hypot(xr, zl)))


def _ground_sigma(dep_rad: float, cfg: DistanceConfig, extra: float = 0.0) -> float:
    ang = math.radians(cfg.angle_sigma_deg) / max(1e-6, math.sin(dep_rad) * math.cos(dep_rad))
    return math.sqrt(cfg.height_rel_sigma ** 2 + ang ** 2 + extra ** 2)


def ground_plane_distance(
    cam: CameraModel, pose: Optional[CameraPose], face_center: Point, person: Optional[BBox],
    cfg: DistanceConfig,
) -> Tuple[Optional[DistanceEstimate], Optional[float]]:
    """Method 2.  Returns (slant distance to the face, horizontal ground distance)."""
    if pose is None or pose.height_m <= 0:
        return None, None
    if person is not None and person.y2 < cam.height - 1 and person.h >= cfg.min_px:
        dep = depression_deg(cam, (person.center[0], person.y2), pose)
        if dep >= cfg.min_depression_deg:
            d = math.radians(dep)
            ground = pose.height_m / math.tan(d)
            slant = math.hypot(ground, pose.height_m - cfg.face_above_ground_m)
            return DistanceEstimate("ground_plane", slant, _ground_sigma(d, cfg)), ground
    dh = pose.height_m - cfg.face_above_ground_m
    if abs(dh) >= 1.0:  # needs a real height difference between camera and face
        dep = depression_deg(cam, face_center, pose)
        if dep * dh > 0 and abs(dep) >= cfg.min_depression_deg:
            d = math.radians(abs(dep))
            ground = abs(dh) / math.tan(d)
            slant = math.hypot(ground, dh)
            extra = 0.15 / abs(dh)   # people's face heights vary ~±0.15 m
            return DistanceEstimate("ground_plane_face", slant, _ground_sigma(d, cfg, extra)), ground
    return None, None


def rangefinder_distance(aim: Aim, range_m: Optional[float], cfg: DistanceConfig) -> Optional[DistanceEstimate]:
    if range_m is None or range_m <= 0:
        return None
    half = cfg.rangefinder_beam_deg / 2.0
    if abs(aim.yaw_deg) > half or abs(aim.pitch_deg) > half:
        return None
    return DistanceEstimate("rangefinder", range_m, cfg.rangefinder_rel_sigma)


def angular_size_distance(real_size_m: float, theta_rad: float) -> Optional[float]:
    if theta_rad <= 0:
        return None
    return real_size_m / (2.0 * math.tan(theta_rad / 2.0))


def aim_at(cam: CameraModel, p: Point) -> Aim:
    u, v = p
    x, y = cam.undistort_point(u, v)
    yaw = math.degrees(math.atan2(x, 1.0))
    pitch = math.degrees(math.atan2(-y, math.sqrt(x * x + 1.0)))
    return Aim(
        center_px=(u, v),
        offset_px=(u - cam.cx, v - cam.cy),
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


def estimate_distances(
    cam: CameraModel,
    face: Optional[BBox],
    landmarks: Dict[str, Point],
    person: Optional[BBox],
    cfg: DistanceConfig,
) -> List[DistanceEstimate]:
    """Method 1: every body-size cue that works.  face: None if its box wasn't really measured."""
    out: List[DistanceEstimate] = []
    if face is not None:
        cx, cy = face.center
        if face.w >= cfg.min_px:
            d = angular_size_distance(cfg.face_width_m, cam.angle_between((face.x, cy), (face.x2, cy)))
            if d:
                out.append(DistanceEstimate("face_width", d, cfg.sigma_face_width))
        if face.h >= cfg.min_px:
            d = angular_size_distance(cfg.face_height_m, cam.angle_between((cx, face.y), (cx, face.y2)))
            if d:
                out.append(DistanceEstimate("face_height", d, cfg.sigma_face_height))
    le, re = landmarks.get("left_eye"), landmarks.get("right_eye")
    if le and re and math.dist(le, re) >= cfg.min_px:
        d = angular_size_distance(cfg.ipd_m, cam.angle_between(le, re))
        if d:
            out.append(DistanceEstimate("ipd", d, cfg.sigma_ipd))
    if person is not None and person.h >= cfg.min_px:
        # Only trust body height if the box isn't clipped by the image border.
        clipped = person.y <= 1 or person.y2 >= cam.height - 1
        if not clipped:
            pcx = person.center[0]
            d = angular_size_distance(cfg.person_height_m, cam.angle_between((pcx, person.y), (pcx, person.y2)))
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


def fused_sigma(estimates: Sequence[DistanceEstimate]) -> Optional[float]:
    """Relative 1-sigma of the fused value (treating the cues as independent)."""
    den = sum(1.0 / e.rel_sigma ** 2 for e in estimates if e.rel_sigma > 0)
    return 1.0 / math.sqrt(den) if den else None


def combine(size_ests: Sequence[DistanceEstimate], ground: Optional[DistanceEstimate],
            rangefinder: Optional[DistanceEstimate], stereo: Optional[DistanceEstimate] = None) -> Optional[float]:
    """Best overall distance.  Measured by two cameras (+ rangefinder) if possible, otherwise estimated:
    method 1 (all size cues as ONE estimate) + method 2 + rangefinder."""
    if stereo is not None:
        return fuse([e for e in (stereo, rangefinder) if e is not None])
    parts = []
    if size_ests:
        # the size cues share one bias (how big this person really is), so don't
        # let fusing them claim better than ~10 %
        parts.append(DistanceEstimate("size", fuse(size_ests), max(0.10, fused_sigma(size_ests))))
    parts += [e for e in (ground, rangefinder) if e is not None]
    return fuse(parts)
