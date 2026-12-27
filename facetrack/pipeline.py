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
from typing import Callable, Dict, List, Optional

from .camera import CameraModel
from .geometry import (CameraPose, DistanceConfig, aim_at, combine, estimate_distances, fuse,
                       ground_plane_distance, rangefinder_distance)
from .tracker import Tracker, TrackerConfig
from .types import BBox, Detection, DistanceEstimate, FaceResult, FrameResult, GroupResult, Point

# The three flight modes:
#   follow  lock onto the first person seen and only ever follow them (recognised again by
#           their face and clothes after being lost); the drone moves to keep its distance and turns
#           to search when they are gone.  Hand gestures: only a fist.
#   tripod  one person, whoever is there; the drone only turns and goes up/down.  Hand
#           gestures: pointing adds the fingertip as a target point, open palm takes a photo.
#   group   centre the box around everyone; turn and up/down only.  Open palm takes a photo.
# A fist switches to tripod with one person in view, to group with more.  In tripod
# and group thumbs up switches to follow, and two fingers start or stop a video.
MODES = ("follow", "tripod", "group")
MODE_GESTURES = {"follow": ("fist",), "tripod": ("point", "photo", "fist", "follow", "video"),
                 "group": ("photo", "fist", "follow", "video")}


def check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def next_mode(mode: str) -> str:
    return MODES[(MODES.index(mode) + 1) % len(MODES)]


# (box, rough distance or None) -> distance measured with two cameras, or None (see stereo.py)
Depth = Callable[[BBox, Optional[float]], Optional[DistanceEstimate]]

# landmarks -> face signature, or None if this view can't be judged (see faceid.py)
FaceSig = Callable[[Dict[str, Point]], Optional[tuple]]


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def appearance_similarity(a, b) -> float:
    """Histogram intersection of two normalised signatures: 1 = same colours, 0 = nothing alike."""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(min(x, y) for x, y in zip(a, b))


@dataclass
class PipelineConfig:
    distance: DistanceConfig = field(default_factory=DistanceConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    mode: str = "tripod"          # follow | tripod | group (see MODES)
    reacquire_similarity: float = 0.55   # follow: how alike (0..1) clothes must be to re-lock after a loss
    # Face signatures (0..1, faceid.py): photos of one person are almost always above 0.40, and
    # two different people are below 0.25 about 97% of the time and below 0.40 about 99.97%.
    face_similarity: float = 0.40        # follow: this alike = the same person
    stranger_similarity: float = 0.25    # follow: less alike than this = somebody else
    depth_hold: int = 5                  # two cameras: keep the last measurement for this many frames
    min_face_score: float = 0.5
    min_person_score: float = 0.4
    # Default camera pose for method 2 (ground plane).  Overridden per frame by
    # process(..., pose=...) when the flight controller supplies height/tilt.
    default_pose: Optional[CameraPose] = None

    def __post_init__(self):
        check_mode(self.mode)


@dataclass
class _Candidate:
    bbox: BBox
    score: float
    landmarks: Dict[str, Point]
    person: Optional[BBox]
    derived: bool          # face box guessed from a body box (no face measurement)
    from_landmarks: bool   # face box built from pose keypoints
    appearance: Optional[tuple]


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


def _torso(p: BBox) -> BBox:
    """The part of a body box that is surely the person, not the background beside them."""
    return BBox(p.x + 0.3 * p.w, p.y + 0.2 * p.h, 0.4 * p.w, 0.3 * p.h)


class FaceTrackPipeline:
    def __init__(self, camera: CameraModel, cfg: Optional[PipelineConfig] = None):
        self.camera = camera
        self.cfg = cfg or PipelineConfig()
        self.tracker = Tracker(self.cfg.tracker)
        self.reset_lock()
        self.last: Optional[FrameResult] = None
        self._counts: List[tuple] = []    # (time, number of faces) over the last second
        self._last_yaw = 0.0

    # --------------------------------------------------------------- helpers
    def _candidates(self, detections: List[Detection]) -> List[_Candidate]:
        faces = [d for d in detections if d.label == "face" and d.score >= self.cfg.min_face_score]
        persons = [d for d in detections if d.label == "person" and d.score >= self.cfg.min_person_score]
        used = set()
        out: List[_Candidate] = []
        for f in faces:
            around = [i for i, p in enumerate(persons) if i not in used and p.bbox.contains(f.bbox.center)]
            if around:   # the smallest body box around the face is its owner
                i = min(around, key=lambda i: persons[i].bbox.area)
                used.add(i)
                p = persons[i]
                out.append(_Candidate(f.bbox, f.score, {**p.landmarks, **f.landmarks}, p.bbox, False, False,
                                      f.appearance or p.appearance))
            else:
                out.append(_Candidate(f.bbox, f.score, f.landmarks, None, False, False, f.appearance))
        for i, p in enumerate(persons):
            if i in used:
                continue
            fb = _face_from_landmarks(p.landmarks)
            if fb is not None:
                out.append(_Candidate(fb, p.score, p.landmarks, p.bbox, False, True, p.appearance))
            else:   # body-only detector: guess where the head is
                out.append(_Candidate(_face_from_person(p.bbox), p.score, {}, p.bbox, True, False, p.appearance))
        return out

    def _select_any(self, faces: List[FaceResult]) -> Optional[FaceResult]:
        """tripod: keep the current person while visible, else take the biggest (nearest) face."""
        if not faces:
            self.locked_id = None
            return None
        for f in faces:
            if f.track_id == self.locked_id:
                return f
        best = max(faces, key=lambda f: f.bbox.area)
        self.locked_id = best.track_id
        return best

    def _select_follow(self, faces: List[FaceResult], t: float,
                       face_sig: Optional[FaceSig]) -> Optional[FaceResult]:
        """follow: the first person seen, and nobody else.  Their face is learned while they are
        followed and re-checked every second.  After a loss a face match takes them back; clothes
        colours only decide about people whose face can't be judged (too small, side view, no model)."""
        if self.locked_id is None and not self.follow_lost and self._select_any(faces) is None:
            return None   # nobody seen yet
        for f in faces:
            if f.track_id == self.locked_id:
                if self.follow_lost:
                    self.follow_lost, self._next_check = False, t   # back after a gap: check now
                if self._still_them(f, t, face_sig):
                    return f
                self._votes = {f.track_id: 0}   # a stranger: their clothes don't count any more
                self.locked_id = None
        # lost
        if not self.follow_lost:
            self.follow_lost, self._next_check = True, t
        f = self._find_again(faces, t, face_sig)
        if f is not None:
            self.locked_id, self.follow_lost = f.track_id, False
            self._doubt, self._votes = 0, {}
        return f

    def _still_them(self, f: FaceResult, t: float, face_sig: Optional[FaceSig]) -> bool:
        """Learn the followed person's face and clothes; False once they are someone else's
        (the tracker can jump to another person when two people cross)."""
        cfg = self.cfg
        if face_sig is None:   # clothes only
            if (self.lock_sig is None or f.appearance is None
                    or appearance_similarity(self.lock_sig, f.appearance) >= cfg.reacquire_similarity):
                self._doubt = 0
                self._learn_clothes(f.appearance)
            else:              # other clothes: learn nothing, and let go if it lasts
                self._doubt += 1
            return self._doubt < 8
        if t < self._next_check:
            return True
        sig = face_sig(f.landmarks)
        if sig is None:                 # can't judge this view: try again on the next frame
            if not self.lock_faces:
                self._learn_clothes(f.appearance)
            return True
        sim = self._face_similarity(sig)
        if len(self.lock_faces) < 3:    # just locked: learn a few views straight away
            self.lock_faces.append(sig)
        elif sim < cfg.face_similarity:   # not a match: learn nothing, look again soon
            self._doubt += 5 if sim < cfg.stranger_similarity else 1
            self._next_check = t + 0.2
            return self._doubt < 15       # 3 clear strangers, or about 3 s of unsure looks
        elif sim < 0.6 and len(self.lock_faces) < 10:   # them, from a new angle
            self.lock_faces.append(sig)
        self._doubt = 0
        self._next_check = t + (0.2 if len(self.lock_faces) < 3 else 1.0)
        self._learn_clothes(f.appearance)
        return True

    def _find_again(self, faces: List[FaceResult], t: float,
                    face_sig: Optional[FaceSig]) -> Optional[FaceResult]:
        by_clothes = faces
        if self.lock_faces and face_sig is not None:
            if t < self._next_check:
                return None
            by_clothes = []
            # The model is slow on a Pi: judge one face per frame, taking turns.
            for f in sorted(faces, key=lambda f: self._judged.get(f.track_id, -math.inf)):
                sig = face_sig(f.landmarks)
                if sig is None:
                    if f.track_id not in self._votes:
                        by_clothes.append(f)
                    continue
                self._judged[f.track_id] = t
                if self._face_similarity(sig) < self.cfg.face_similarity:
                    self._votes[f.track_id] = 0
                    if all(g.track_id in self._votes for g in faces):   # only strangers here: slow down
                        self._next_check = t + 0.2
                    break
                self._votes[f.track_id] = self._votes.get(f.track_id, 0) + 1
                if self._votes[f.track_id] < 2:   # two matches in a row, so one fluke isn't enough
                    break
                self.recognised_by = "face"
                return f
            if self.lock_sig is None:
                return None
        if not by_clothes:
            return None
        if self.lock_sig is None:
            return faces[0] if len(faces) == 1 else None
        sim, f = max(((appearance_similarity(self.lock_sig, f.appearance), f) for f in by_clothes),
                     key=lambda x: x[0])
        if sim < self.cfg.reacquire_similarity:
            return None
        self.recognised_by = "clothes"
        return f

    def _face_similarity(self, sig: tuple) -> float:
        """Best cosine similarity to the faces learned so far."""
        return max((sum(a * b for a, b in zip(sig, known)) for known in self.lock_faces), default=0.0)

    def _learn_clothes(self, sig) -> None:
        if sig is None:
            return
        if self.lock_sig is None:
            self.lock_sig = sig
        else:   # adapt slowly to lighting changes
            self.lock_sig = tuple(0.9 * a + 0.1 * b for a, b in zip(self.lock_sig, sig))

    def reset_lock(self) -> None:
        """follow mode: forget the person; the next person seen becomes the new one."""
        self.locked_id: Optional[int] = None
        self.lock_sig: Optional[tuple] = None    # clothes colours
        self.lock_faces: List[tuple] = []        # face signatures, from different angles
        self.recognised_by = ""                  # how they were last found again: "face" or "clothes"
        self.follow_lost = False
        self._next_check = -math.inf             # when to look at faces again
        self._doubt = 0                          # grows while the followed face doesn't match, 0 on a match
        self._votes: Dict[int, int] = {}         # while lost: track id -> face matches in a row
        self._judged: Dict[int, float] = {}      # while lost: track id -> when its face was last judged

    def set_mode(self, mode: str) -> None:
        check_mode(mode)
        self.cfg.mode = mode
        self.reset_lock()

    # -------------------------------------------------------------- gestures
    def gestures_allowed(self):
        """Hand gestures that count in the current mode."""
        return MODE_GESTURES[self.cfg.mode]

    def hand_owners(self) -> List[BBox]:
        """Faces to look for hands around: the followed person, or everyone in the other modes."""
        if self.last is None:
            return []
        if self.cfg.mode == "follow" and self.last.target_face is not None:
            return [self.last.target_face.bbox]
        return [f.bbox for f in self.last.faces]

    def on_gesture(self, action: str, hand_px: Point) -> Optional[str]:
        """Act on "fist" (tripod with one person in view, group with more) or "follow" (thumbs
        up).  Returns a message when the mode changed."""
        if action not in ("fist", "follow"):
            return None
        mode = action
        if action == "fist":   # the usual number of people over the last second: ignores a flickering face
            seen = sorted(n for _, n in self._counts)
            mode = "group" if seen and seen[len(seen) // 2] > 1 else "tripod"
        if mode == self.cfg.mode:
            return None
        person = self.locked_id if self.cfg.mode == "follow" else None
        if person is None and self.last is not None and self.last.faces:   # whoever owns the hand
            person = min(self.last.faces, key=lambda f: math.dist(f.bbox.center, hand_px) / max(f.bbox.w, 1.0)).track_id
        self.set_mode(mode)
        self.locked_id = person
        return f"{'fist' if action == 'fist' else 'thumbs up'}: {mode} mode"

    def _best_distance(self, track, stereo: Optional[DistanceEstimate], best: Optional[float]):
        """(two-camera distance, best distance), smoothed.  A short gap in the measurements keeps the
        last one, so the distance doesn't jump to the rougher estimate and back."""
        sm = self.tracker.smooth_distance
        if stereo is not None:
            if track.depth_age is None:      # from estimate to measurement: start afresh
                track.distances.pop("stereo", None)
                track.distances.pop("combined", None)
            track.depth_age = 0
        elif track.depth_age is not None:
            track.depth_age += 1
            if track.depth_age > self.cfg.depth_hold:
                track.depth_age = None
        if track.depth_age is None:
            return None, sm(track, best, "combined")
        return (sm(track, stereo.distance_m if stereo else None, "stereo"),
                sm(track, best if stereo else None, "combined"))

    # ------------------------------------------------------------------ main
    def process(
        self,
        detections: List[Detection],
        timestamp: float = 0.0,
        pose: Optional[CameraPose] = None,
        rangefinder_m: Optional[float] = None,
        finger_px: Optional[Point] = None,
        face_sig: Optional[FaceSig] = None,
        depth: Optional[Depth] = None,
    ) -> FrameResult:
        """pose: camera height/tilt for method 2 (else cfg.default_pose; None disables it).
        rangefinder_m: forward rangefinder reading, used when the target is inside its beam.
        finger_px: tip of a pointing finger (tripod mode only): treated like a second target
        point, so the camera centres the box around the person and the fingertip.
        face_sig: recognises faces in this frame (follow mode only, see faceid.FaceId.on).
        depth: measures distances in this frame with two cameras (see stereo.StereoDepth.on)."""
        cam, cfg = self.camera, self.cfg
        pose = pose if pose is not None else cfg.default_pose
        matched = self.tracker.update(self._candidates(detections))
        faces: List[FaceResult] = []
        for track, cand in matched:
            box = track.bbox  # smoothed
            aim = aim_at(cam, box.center)
            size_ests = estimate_distances(
                cam, None if cand.derived or cand.from_landmarks else box, cand.landmarks, cand.person, cfg.distance)
            ground_est, ground_m = ground_plane_distance(cam, pose, box.center, cand.person, cfg.distance)
            range_est = rangefinder_distance(aim, rangefinder_m, cfg.distance)
            sm = self.tracker.smooth_distance
            d_size = sm(track, fuse(size_ests), "size") if size_ests else None
            d_ground = sm(track, ground_est.distance_m, "ground") if ground_est else None
            ground_m = sm(track, ground_m, "ground_h") if ground_m is not None else None
            stereo_est = None
            if depth is not None:
                stereo_est = depth(_torso(cand.person) if cand.derived else cand.bbox, fuse(size_ests))
            d_stereo, dist = self._best_distance(track, stereo_est, combine(size_ests, ground_est, range_est, stereo_est))
            faces.append(FaceResult(
                track_id=track.id, bbox=box, score=cand.score, aim=aim,
                distances=size_ests + [e for e in (ground_est, stereo_est, range_est) if e is not None],
                distance_m=dist, distance_size_m=d_size, distance_ground_m=d_ground,
                distance_stereo_m=d_stereo, distance_range_m=range_est.distance_m if range_est else None,
                ground_distance_m=ground_m,
                derived_from_person=cand.derived, person_bbox=cand.person, landmarks=cand.landmarks,
                appearance=cand.appearance,
            ))
        faces.sort(key=lambda f: f.track_id)
        self._counts = [c for c in self._counts if 0 <= timestamp - c[0] < 1.0] + [(timestamp, len(faces))]

        group = None
        if faces:
            ub = faces[0].bbox
            for f in faces[1:]:
                ub = ub.union(f.bbox)
            group = GroupResult(len(faces), ub, aim_at(cam, ub.center), _mean(f.distance_m for f in faces))

        mode = cfg.mode
        finger = aim_at(cam, finger_px) if (finger_px is not None and mode == "tripod") else None
        target = tbox = sel = None
        kind, tdist, tsize, tground, tstereo, search = "none", None, None, None, None, 0
        if mode == "group":
            if group is not None:
                target, kind, tdist, tbox = group.aim, "group", group.distance_m, group.bbox
                tsize, tground = _mean(f.distance_size_m for f in faces), _mean(f.distance_ground_m for f in faces)
                tstereo = _mean(f.distance_stereo_m for f in faces)
        else:
            sel = self._select_follow(faces, timestamp, face_sig) if mode == "follow" else self._select_any(faces)
            if sel is not None:
                target, kind, tbox = sel.aim, f"face:{sel.track_id}", sel.bbox
                tdist, tsize, tground = sel.distance_m, sel.distance_size_m, sel.distance_ground_m
                tstereo = sel.distance_stereo_m
                if finger is not None:
                    # the fingertip counts as a second "person": centre the box around both
                    fx, fy = finger_px
                    tbox = sel.bbox.union(BBox(fx, fy, 0.0, 0.0))
                    target, kind = aim_at(cam, tbox.center), kind + "+finger"
                self._last_yaw = target.yaw_deg
            elif mode == "follow" and self.follow_lost:
                kind = "lost"
                search = 1 if self._last_yaw >= 0 else -1   # turn the way they were last seen
        self.last = FrameResult(timestamp, faces, group, target, kind, tdist, tsize, tground, tstereo,
                                finger, mode, tbox, search, sel,
                                self.recognised_by if mode == "follow" and sel is not None else "")
        return self.last
