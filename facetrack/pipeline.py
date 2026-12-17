"""The core: detections in, faces + distances + aim angles out.

This module never touches a camera, a window or a serial port, so the same
object can be driven by the laptop app, by a ROS 2 node, or by results that
come from the Grove Vision AI V2 over USB/UART.

    pipe = FaceTrackPipeline(CameraModel.from_preset("generic_webcam", 1280, 720))
    result = pipe.process(detections, timestamp)
    result.target.yaw_deg, result.target.pitch_deg, result.target_distance_m
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .camera import CameraModel
from .geometry import (CameraPose, DistanceConfig, aim_at, combine, estimate_distances, fuse,
                       ground_plane_distance, rangefinder_distance)
from .tracker import Tracker, TrackerConfig
from .types import BBox, Detection, FaceResult, FrameResult, GroupResult, Point

TARGET_MODES = ("sticky", "group", "largest", "closest", "pointed")


@dataclass
class PipelineConfig:
    distance: DistanceConfig = field(default_factory=DistanceConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    target_mode: str = "sticky"   # sticky: keep following the same person; group: centroid of everyone
    min_face_score: float = 0.5
    min_person_score: float = 0.4
    guess_face_from_person: bool = True   # with a body-only detector, guess where the head is
    # Default camera pose for method 2 (ground plane).  Overridden per frame by
    # process(..., pose=...) when the flight controller supplies height/tilt.
    default_pose: Optional[CameraPose] = None


@dataclass
class _Candidate:
    bbox: BBox
    score: float
    landmarks: Dict[str, Point]
    person: Optional[BBox]
    derived: bool          # face box guessed from a body box (no face measurement)
    from_landmarks: bool   # face box built from pose keypoints


def _face_from_landmarks(lm: Dict[str, Point]) -> Optional[BBox]:
    pts = [lm[k] for k in ("left_eye", "right_eye", "nose") if k in lm]
    if len(pts) < 2:
        return None
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    if "left_ear" in lm and "right_ear" in lm:
        w = math.dist(lm["left_ear"], lm["right_ear"]) * 1.1
    elif "left_eye" in lm and "right_eye" in lm:
        w = math.dist(lm["left_eye"], lm["right_eye"]) * 2.4
    else:
        return None
    w = max(w, 4.0)
    return BBox.from_center(cx, cy + 0.1 * w, w, w * 1.25)


def _face_from_person(p: BBox) -> BBox:
    # Full standing body ~7.5 heads tall; for a cropped (upper body) box the
    # head is roughly the top fifth.  Pick by aspect ratio.
    full_body = p.h > 1.8 * p.w
    head_h = p.h / 7.5 if full_body else p.h / 3.5
    head_w = min(p.w, head_h * 0.8)
    return BBox.from_center(p.center[0], p.y + head_h * 0.55, head_w, head_h)


class FaceTrackPipeline:
    def __init__(self, camera: CameraModel, cfg: Optional[PipelineConfig] = None):
        self.camera = camera
        self.cfg = cfg or PipelineConfig()
        if self.cfg.target_mode not in TARGET_MODES:
            raise ValueError(f"target_mode must be one of {TARGET_MODES}")
        self.tracker = Tracker(self.cfg.tracker)
        self.locked_id: Optional[int] = None

    def set_camera(self, camera: CameraModel) -> None:
        self.camera = camera

    # --------------------------------------------------------------- helpers
    def _candidates(self, detections: List[Detection]) -> List[_Candidate]:
        faces = [d for d in detections if d.label == "face" and d.score >= self.cfg.min_face_score]
        persons = [d for d in detections if d.label == "person" and d.score >= self.cfg.min_person_score]
        used = set()
        out: List[_Candidate] = []
        for f in faces:
            owner = None
            for i, p in enumerate(persons):
                if i not in used and p.bbox.contains(f.bbox.center):
                    if owner is None or p.bbox.area < persons[owner].bbox.area:
                        owner = i
            if owner is not None:
                used.add(owner)
            lm = dict(f.landmarks)
            if owner is not None:
                for k, v in persons[owner].landmarks.items():
                    lm.setdefault(k, v)
            out.append(_Candidate(f.bbox, f.score, lm,
                                  persons[owner].bbox if owner is not None else None, False, False))
        for i, p in enumerate(persons):
            if i in used:
                continue
            fb = _face_from_landmarks(p.landmarks)
            if fb is not None:
                out.append(_Candidate(fb, p.score, dict(p.landmarks), p.bbox, False, True))
            elif self.cfg.guess_face_from_person:
                out.append(_Candidate(_face_from_person(p.bbox), p.score, {}, p.bbox, True, False))
        return out

    def _select(self, faces: List[FaceResult]) -> Optional[FaceResult]:
        if not faces:
            self.locked_id = None
            return None
        mode = self.cfg.target_mode
        if mode == "closest":
            known = [f for f in faces if f.distance_m is not None]
            if known:
                return min(known, key=lambda f: f.distance_m)
        if mode == "sticky":
            for f in faces:
                if f.track_id == self.locked_id:
                    return f
        best = max(faces, key=lambda f: f.bbox.area)
        self.locked_id = best.track_id
        return best

    def lock(self, track_id: Optional[int]) -> None:
        """Force the sticky target to a specific person (e.g. from a UI click)."""
        self.locked_id = track_id

    # ------------------------------------------------------------------ main
    def process(
        self,
        detections: List[Detection],
        timestamp: float = 0.0,
        pose: Optional[CameraPose] = None,
        rangefinder_m: Optional[float] = None,
        pointed_px: Optional[Point] = None,
    ) -> FrameResult:
        """pose: camera height/tilt for method 2 (else cfg.default_pose; None disables it).
        rangefinder_m: forward rangefinder reading, used when the target is inside its beam."""
        cam, cfg = self.camera, self.cfg
        pose = pose if pose is not None else cfg.default_pose
        matched = self.tracker.update(self._candidates(detections))
        faces: List[FaceResult] = []
        for track, cand in matched:
            box = track.bbox  # smoothed
            aim = aim_at(cam, box.center)
            size_ests = estimate_distances(
                cam, None if cand.from_landmarks else box, cand.landmarks, cand.person,
                cfg.distance, face_is_guess=cand.derived,
            )
            ground_est, ground_m = ground_plane_distance(cam, pose, box.center, cand.person, cfg.distance)
            range_est = rangefinder_distance(aim, rangefinder_m, cfg.distance)
            sm = self.tracker.smooth_distance
            d_size = sm(track, fuse(size_ests), "size") if size_ests else None
            d_ground = sm(track, ground_est.distance_m, "ground") if ground_est else None
            ground_m = sm(track, ground_m, "ground_h") if ground_m is not None else None
            dist = sm(track, combine(size_ests, ground_est, range_est), "combined")
            faces.append(FaceResult(
                track_id=track.id, bbox=box, score=cand.score, aim=aim,
                distances=size_ests + [e for e in (ground_est, range_est) if e is not None],
                distance_m=dist, distance_size_m=d_size, distance_ground_m=d_ground,
                distance_range_m=range_est.distance_m if range_est else None, ground_distance_m=ground_m,
                derived_from_person=cand.derived, person_bbox=cand.person, landmarks=cand.landmarks,
            ))
        faces.sort(key=lambda f: f.track_id)

        group = None
        if faces:
            ub = faces[0].bbox
            for f in faces[1:]:
                ub = ub.union(f.bbox)
            ds = [f.distance_m for f in faces if f.distance_m is not None]
            group = GroupResult(len(faces), ub, aim_at(cam, ub.center), sum(ds) / len(ds) if ds else None)

        def mean(xs):
            xs = [x for x in xs if x is not None]
            return sum(xs) / len(xs) if xs else None

        pointed = aim_at(cam, pointed_px) if pointed_px is not None else None
        if cfg.target_mode == "pointed":
            # follow the spot you point at (hand gesture); nothing to follow when not pointing
            target, kind, tdist, tsize, tground = pointed, ("pointed" if pointed else "none"), None, None, None
        elif cfg.target_mode == "group" and group is not None:
            target, kind, tdist = group.aim, "group", group.distance_m
            tsize, tground = mean(f.distance_size_m for f in faces), mean(f.distance_ground_m for f in faces)
        else:
            sel = self._select(faces)
            target = sel.aim if sel else None
            kind = f"face:{sel.track_id}" if sel else "none"
            tdist = sel.distance_m if sel else None
            tsize = sel.distance_size_m if sel else None
            tground = sel.distance_ground_m if sel else None
        return FrameResult(timestamp, (cam.width, cam.height), faces, group, target, kind, tdist, tsize, tground,
                           pointed)
