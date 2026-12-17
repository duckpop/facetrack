import math
import os

import pytest

from facetrack import BBox, CameraModel, Detection, FaceTrackPipeline, PipelineConfig
from facetrack.gestures import GestureConfig, GestureTracker, Hand, classify
from facetrack.pipeline import mode_gestures


def make_hand(extended, wrist=(300, 400), up=(0.0, -1.0), scale=1.0):
    """Synthetic 21-point hand.  extended: set of fingers that are straight
    ("index", "middle", "ring", "pinky").  `up` is the direction the fingers point."""
    ux, uy = up
    n = math.hypot(ux, uy)
    ux, uy = ux / n, uy / n
    px, py = -uy, ux                           # sideways
    wx, wy = wrist
    pts = [(wx, wy)] + [(wx + px * 30 * scale, wy + py * 30 * scale)] * 4   # thumb (unused)
    for k, f in enumerate(("index", "middle", "ring", "pinky")):
        side = (k - 1.5) * 18 * scale
        bx, by = wx + ux * 70 * scale + px * side, wy + uy * 70 * scale + py * side   # knuckle
        if f in extended:
            seg = [30, 55, 75]
            joints = [(bx + ux * s * scale, by + uy * s * scale) for s in seg]
        else:  # curled back toward the palm
            joints = [(bx + ux * 20 * scale, by + uy * 20 * scale), (bx + ux * 10 * scale, by + uy * 10 * scale),
                      (bx - ux * 15 * scale, by - uy * 15 * scale)]
        pts += [(bx, by)] + joints
    assert len(pts) == 21
    return Hand(pts)


def test_classify_point_palm_fist():
    assert classify(make_hand({"index"})) == "point"
    assert classify(make_hand({"index", "middle", "ring", "pinky"})) == "open_palm"
    assert classify(make_hand(set())) == ""
    assert classify(make_hand({"index", "middle"})) == ""          # victory sign is neither
    assert classify(make_hand(set()).__class__(make_hand(set()).landmarks, label="Open_Palm")) == "open_palm"
    # pointing sideways works too, not just up
    assert classify(make_hand({"index"}, up=(1.0, 0.2))) == "point"


def test_pointing_marks_the_fingertip_after_a_few_frames():
    g = GestureTracker(GestureConfig(point_frames=3, smooth=1.0))
    hand = make_hand({"index"}, wrist=(600, 600), up=(0.0, -1.0))
    assert g.update([hand], (1280, 720), 0.0).finger_px is None
    assert g.update([hand], (1280, 720), 0.1).finger_px is None
    r = g.update([hand], (1280, 720), 0.2)
    assert r.pointing and r.finger_px == pytest.approx(hand.landmarks[8])
    assert g.update([make_hand(set())], (1280, 720), 0.3).finger_px is None   # fist: stops


def test_gestures_per_mode():
    assert mode_gestures("follow") == ()
    assert set(mode_gestures("tripod")) == {"point", "photo"}
    assert mode_gestures("group") == ("photo",)
    # group: pointing is ignored, the palm photo still works
    g = GestureTracker(GestureConfig(point_frames=1, hold_s=0.0))
    assert not g.update([make_hand({"index"})], (640, 480), 0.0, mode_gestures("group")).pointing
    assert g.update([make_hand({"index", "middle", "ring", "pinky"})], (640, 480), 0.1, ("photo",)).photo
    # follow: nothing
    g = GestureTracker(GestureConfig(point_frames=1, hold_s=0.0))
    assert not g.update([make_hand({"index", "middle", "ring", "pinky"})], (640, 480), 0.0, ()).photo


def test_open_palm_photo_debounce_and_cooldown():
    g = GestureTracker(GestureConfig(hold_s=0.5, cooldown_s=2.0))
    palm, fist = make_hand({"index", "middle", "ring", "pinky"}), make_hand(set())
    shots = []
    t = 0.0
    def step(h):
        nonlocal t
        r = g.update([h], (640, 480), t)
        shots.append(r.photo)
        t += 0.1
        return r
    for _ in range(4):
        assert not step(palm).photo                     # held 0.0-0.3 s: not yet
    assert 0 < step(palm).palm_progress <= 1
    for _ in range(10):
        step(palm)                                      # keeps holding: only ONE photo
    assert sum(shots) == 1
    step(fist)
    for _ in range(12):
        step(palm)                                      # new palm, held past the 2 s cooldown -> second photo
    assert sum(shots) == 2
    step(fist)
    for _ in range(6):
        step(palm)                                      # within 2 s cooldown -> no photo
    assert sum(shots) == 2


def test_finger_and_person_are_centred_together_in_tripod_mode():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    pipe = FaceTrackPipeline(cam, PipelineConfig(mode="tripod"))
    face = Detection(BBox(600, 300, 80, 100), 0.9)
    pipe.process([face], 0.0)
    res = pipe.process([face], 0.1, finger_px=(1000.0, 200.0))
    assert res.target_kind.endswith("+finger")
    box = res.target_bbox
    assert box.x2 == pytest.approx(1000) and box.y == pytest.approx(200)
    assert res.target.center_px == pytest.approx(box.center)
    assert res.finger is not None and res.finger.yaw_deg > 0
    # a finger but no person: no tracking
    res = pipe.process([], 0.2, finger_px=(1000.0, 200.0))
    assert res.target is None and res.target_kind == "none"
    # group mode ignores the finger
    pipe.set_mode("group")
    pipe.process([face], 0.3)
    res = pipe.process([face], 0.4, finger_px=(1000.0, 200.0))
    assert res.target_kind == "group" and res.finger is None


MODEL = os.path.expanduser("~/.cache/facetrack/gesture_recognizer.task")
IMG = "/tmp/mp/pointing_up.jpg"


@pytest.mark.skipif(not (os.path.exists(MODEL) and os.path.exists(IMG)), reason="mediapipe model/test image missing")
def test_mediapipe_pointing_image():
    pytest.importorskip("mediapipe")
    import cv2
    from facetrack.hands import GestureEngine, MediaPipeHands
    eng = GestureEngine(MediaPipeHands(), photo_dir="/tmp/facetrack_photos_test", detect_width=0)
    img = cv2.imread(IMG)
    r = None
    for i in range(4):
        r, _ = eng.step(img, i * 0.05)
    assert r.gestures == ["point"] and r.pointing
    tip = r.hands[0].landmarks[8]
    assert r.finger_px == pytest.approx(tip, abs=15)
    eng.hands.close()
