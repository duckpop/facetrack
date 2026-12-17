"""The ESP32 C++ core must agree with the Python core.  Needs g++ (skipped otherwise)."""

import json
import math
import os
import shutil
import subprocess

import pytest

from facetrack import CameraModel
from facetrack.geometry import (CameraPose, DistanceConfig, aim_at, combine, estimate_distances, fuse,
                                ground_plane_distance, rangefinder_distance)
from facetrack.types import BBox

HERE = os.path.dirname(__file__)
HOST = os.path.join(HERE, "..", "firmware", "host_test")

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")


@pytest.fixture(scope="module")
def built():
    subprocess.run(["bash", os.path.join(HOST, "run_host_test.sh")], check=True, capture_output=True)
    return os.path.join(HOST, "build")


CASES = [
    # W, H, HFOV, aim u v, face box x1 y1 x2 y2, left eye, right eye, person box (0s = none),
    # camera height, tilt, roll (height 0 = no pose), forward rangefinder (0 = none)
    (1280, 720, 70, 640, 360, 600, 300, 680, 400, 620, 340, 660, 340, 0, 0, 0, 0, 0, 0, 0, 0),
    (1280, 720, 70, 1000, 100, 950, 50, 1050, 170, 975, 95, 1025, 96, 930, 40, 1070, 600, 4.0, 15, 0, 0),
    (192, 192, 40, 20, 180, 10, 160, 30, 190, 15, 170, 25, 170, 0, 0, 0, 0, 6.0, 30, 3, 0),
    (640, 480, 100, 600, 30, 560, 10, 630, 90, 575, 40, 610, 41, 540, 5, 650, 300, 3.0, 5, -4, 0),
    (1280, 720, 70, 640, 360, 610, 310, 670, 400, 625, 345, 655, 345, 590, 290, 690, 700, 8.0, 25, 0, 4.2),
]


def opt(x):
    return math.nan if x is None else x


def test_core_parity(built):
    inp = "\n".join(" ".join(str(v) for v in c) for c in CASES) + "\n"
    out = subprocess.run([os.path.join(built, "parity")], input=inp, capture_output=True, text=True, check=True)
    rows = [list(map(float, ln.split())) for ln in out.stdout.strip().splitlines()]
    assert len(rows) == len(CASES)
    grove = CameraModel.from_fov(640, 480, dfov_deg=62).for_model_input(192, 192)
    cfg = DistanceConfig()
    for c, r in zip(CASES, rows):
        W, H, F, u, v, x1, y1, x2, y2, lx, ly, rx, ry, px1, py1, px2, py2, h, tilt, roll, rng = c
        cam = CameraModel.from_fov(W, H, hfov_deg=F)
        a = aim_at(cam, (u, v))
        face = BBox.from_corners(x1, y1, x2, y2)
        person = BBox.from_corners(px1, py1, px2, py2) if py2 > py1 else None
        pose = CameraPose(h, tilt, roll) if h > 0 else None
        size = estimate_distances(cam, face, {"left_eye": (lx, ly), "right_eye": (rx, ry)}, person, cfg)
        by = {e.method: e.distance_m for e in size}
        ground, ground_h = ground_plane_distance(cam, pose, face.center, person, cfg)
        rf = rangefinder_distance(aim_at(cam, face.center), rng or None, cfg)
        expect = [a.yaw_deg, a.pitch_deg, by["face_width"], by["ipd"], fuse(size),
                  opt(ground and ground.distance_m), opt(ground_h), opt(rf and rf.distance_m),
                  combine(size, ground, rf), grove.fx, grove.hfov_deg]
        for got, exp in zip(r, expect):
            if math.isnan(exp):
                assert math.isnan(got), (c, r, expect)
            else:
                assert got == pytest.approx(exp, rel=2e-4, abs=2e-4), (c, r, expect)
    # the cases must actually exercise method 2 and the rangefinder
    assert sum(not math.isnan(r[5]) for r in rows) >= 3 and not math.isnan(rows[-1][7])


def _run_sim(built, name, script):
    out = subprocess.run([os.path.join(built, name)], input=script, capture_output=True, text=True,
                         check=True, cwd=built)
    return [json.loads(ln) for ln in out.stdout.strip().splitlines()]


def test_sketch_face_model(built):
    lines = _run_sim(built, "sim_face", "B 96 96 30 36 90 0\nB 150 60 30 36 90 0\nE\nS INFO\n")
    assert lines[0]["boot"]["w"] == 192
    assert lines[1]["target"] == "face" and abs(lines[1]["yaw_deg"]) < 1e-3
    assert set(lines[1]["cues"]) == {"face_width", "face_height"}
    assert lines[1]["method1_size_m"] > 0 and lines[1]["method2_ground_m"] is None
    assert lines[2]["yaw_deg"] > 0 and lines[2]["pitch_deg"] > 0   # moved right and up
    assert lines[3]["cmd"]["valid"] is False
    assert "cam" in lines[-1]


def test_sketch_pose_model_uses_ipd(built):
    lines = _run_sim(built, "sim_pose", "K 96 100 60 120 90  96 70 90  88 64 90  104 64 90\n")
    d = lines[1]
    assert "ipd" in d["cues"] and "body_height" in d["cues"]
    cam = CameraModel.from_fov(640, 480, dfov_deg=62).for_model_input(192, 192)
    ipd_py = estimate_distances(cam, None, {"left_eye": (88, 64), "right_eye": (104, 64)}, None,
                                DistanceConfig())[0].distance_m
    assert d["cues"]["ipd"] == pytest.approx(ipd_py, rel=1e-3)


def test_sketch_mavlink_messages(built):
    if not os.path.exists(os.path.join(built, "sim_mav")):
        pytest.skip("pymavlink not installed")
    from pymavlink.dialects.v20 import common as m
    _run_sim(built, "sim_mav", "B 150 60 30 36 90 0\nB 150 60 30 36 90 0\nE\n")
    mav = m.MAVLink(None)
    msgs = mav.parse_buffer(open(os.path.join(built, "mav.bin"), "rb").read()) or []
    kinds = [x.get_type() for x in msgs]
    assert kinds[0] == "HEARTBEAT"
    sp = [x for x in msgs if x.get_type() == "SET_POSITION_TARGET_LOCAL_NED"]
    assert sp[0].coordinate_frame == 9 and sp[0].type_mask == 1479
    assert sp[0].yaw_rate > 0                       # face is right of centre -> yaw right
    assert sp[1].vz < 0                             # face above centre -> climb (NED: -z = up), eased in
    assert sp[-1].yaw_rate == 0 and sp[-1].vz == 0  # target lost (tripod mode) -> stop
    assert sp[0].vx == 0                            # tripod: never forward/back
    assert not [x for x in msgs if x.get_type() == "GIMBAL_MANAGER_SET_PITCHYAW"]   # PITCH_MODE 1: no gimbal


def test_sketch_method2_from_flight_controller(built):
    """Feed ATTITUDE + GLOBAL_POSITION_INT from a fake FC; the sketch must report method 2."""
    if not os.path.exists(os.path.join(built, "sim_mav")):
        pytest.skip("pymavlink not installed")
    from pymavlink.dialects.v20 import common as m
    mav = m.MAVLink(None, srcSystem=1, srcComponent=1)
    blob = b"".join(x.pack(mav) for x in (
        m.MAVLink_attitude_message(0, 0.0, math.radians(-10), 0.0, 0, 0, 0),     # nose down 10 deg
        m.MAVLink_global_position_int_message(0, 0, 0, 0, 5000, 0, 0, 0, 0),     # 5 m above home
    ))
    # person standing on the ground: box from head (y=60) to feet (y=170) in the 192x192 model image
    script = f"M {blob.hex()}\nB 96 115 30 110 90 0\nB 96 115 30 110 90 0\n"
    import importlib  # noqa: F401
    lines = _run_sim(built, "sim_mav_person", script) if os.path.exists(os.path.join(built, "sim_mav_person")) \
        else pytest.skip("person build missing")
    d = lines[-1]
    assert d["pose"]["height_m"] == pytest.approx(5.0) and d["pose"]["tilt_down_deg"] == pytest.approx(10.0)
    cam = CameraModel.from_fov(640, 480, dfov_deg=62).for_model_input(192, 192)
    est, g = ground_plane_distance(cam, CameraPose(5.0, 10.0), (96, 70), BBox.from_center(96, 115, 30, 110),
                                   DistanceConfig())
    assert d["method2_ground_m"] == pytest.approx(est.distance_m, rel=1e-3)
    assert d["ground_distance_m"] == pytest.approx(g, rel=1e-3)
    assert "body_height" in d["cues"] and d["method1_size_m"] > 0


def test_sketch_group_mode_matches_python(built):
    script = "S MODE GROUP\nB 40 100 20 20 90 0 70 100 20 20 90 0 150 60 30 40 90 0\n"
    d = _run_sim(built, "sim_face", script)[-1]
    assert d["target"] == "group" and d["group_count"] == 3
    cam = CameraModel.from_fov(640, 480, dfov_deg=62).for_model_input(192, 192)
    from facetrack.types import BBox as B
    ub = B.from_center(40, 100, 20, 20).union(B.from_center(70, 100, 20, 20)).union(B.from_center(150, 60, 30, 40))
    a = aim_at(cam, ub.center)
    assert d["yaw_deg"] == pytest.approx(a.yaw_deg, abs=2e-3)
    assert d["pitch_deg"] == pytest.approx(a.pitch_deg, abs=2e-3)


def test_controller_parity(built):
    """Same command sequence from the C++ and the Python controller (all modes, slew, search)."""
    from facetrack.control import AimController, ControlConfig
    from facetrack.types import Aim
    modes = ["follow", "tripod", "group"]
    seq = []
    t = 0.0
    for mode in (0, 1, 2):
        for i in range(12):
            seq.append((mode, 1, 10.0 - i, 6.0 - 0.8 * i, 9.0 - 0.4 * i if i % 4 else float("nan"), t, 0))
            t += 0.1
        t += 0.05                                   # keep away from the exact 0.5 s timeout (float vs double)
        for i in range(10):                         # target gone: follow searches left after 0.5 s
            seq.append((mode, 0, 0, 0, float("nan"), t, -1))
            t += 0.1
    for vertical, vname in ((0, "climb"), (1, "gimbal")):
        inp = "".join(f"{m} {h} {y} {p} {d} {tt} {sd}\n" for m, h, y, p, d, tt, sd in seq)
        out = subprocess.run([os.path.join(built, "ctlparity"), str(vertical)], input=inp, capture_output=True,
                             text=True, check=True).stdout.split("\n")
        ctl = AimController(ControlConfig(vertical=vname))
        for (m, h, y, p, d, tt, sd), line in zip(seq, out):
            aim = Aim((0, 0), (0, 0), (0, 0), y, p, "") if h else None
            c = ctl.update(aim, None if math.isnan(d) else d, tt, modes[m], sd)
            got = line.split()
            exp = [int(c.valid), c.yaw_rate_dps, c.pitch_rate_dps, c.forward_mps, c.climb_mps, int(c.searching)]
            for g, e in zip(got, exp):
                assert float(g) == pytest.approx(e, abs=1e-4), (vname, m, tt, got, exp)
        assert any(ln.endswith(" 1") for ln in out if ln)   # the search actually happened


def test_sketch_follow_mode_searches_and_ignores_strangers(built):
    # lock onto a face left of centre, it vanishes while two strangers are in view -> lost, search left
    script = ("S MODE FOLLOW\n" + "B 60 96 30 36 90 0\n" * 3 +
              "B 150 60 30 36 90 0 170 140 30 36 90 0\n" * 8)
    lines = [d for d in _run_sim(built, "sim_face", script) if "target" in d]
    assert lines[1]["mode"] == "follow" and lines[1]["target"] == "face"   # [0]: frame before the command
    last = lines[-1]
    assert last["target"] == "lost" and last["search"] == "left"
    assert last["cmd"]["searching"] is True and last["cmd"]["yaw_rate_dps"] < 0
    # one person alone in view -> taken back
    d = [x for x in _run_sim(built, "sim_face", script + "B 150 60 30 36 90 0\n") if "target" in x][-1]
    assert d["target"] == "face"
