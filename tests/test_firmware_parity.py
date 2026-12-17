"""The ESP32 C++ core must agree with the Python core.  Needs g++ (skipped otherwise)."""

import json
import math
import os
import shutil
import subprocess

import pytest

from facetrack import CameraModel
from facetrack.geometry import DistanceConfig, aim_at, estimate_distances, fuse, pick_two
from facetrack.types import BBox

HERE = os.path.dirname(__file__)
HOST = os.path.join(HERE, "..", "firmware", "host_test")

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")


@pytest.fixture(scope="module")
def built():
    subprocess.run(["bash", os.path.join(HOST, "run_host_test.sh")], check=True, capture_output=True)
    return os.path.join(HOST, "build")


CASES = [
    # W, H, HFOV, aim u, v, face box x1 y1 x2 y2, left eye, right eye
    (1280, 720, 70, 640, 360, 600, 300, 680, 400, 620, 340, 660, 340),
    (1280, 720, 70, 1000, 100, 950, 50, 1050, 170, 975, 95, 1025, 96),
    (192, 192, 40, 20, 180, 10, 160, 30, 190, 15, 170, 25, 170),
    (640, 480, 100, 600, 30, 560, 10, 630, 90, 575, 40, 610, 41),
]


def test_core_parity(built):
    inp = "\n".join(" ".join(str(v) for v in c) for c in CASES) + "\n"
    out = subprocess.run([os.path.join(built, "parity")], input=inp, capture_output=True, text=True, check=True)
    rows = [list(map(float, ln.split())) for ln in out.stdout.strip().splitlines()]
    assert len(rows) == len(CASES)
    grove = CameraModel.from_fov(640, 480, dfov_deg=62).for_model_input(192, 192)
    for c, r in zip(CASES, rows):
        W, H, F, u, v, x1, y1, x2, y2, lx, ly, rx, ry = c
        cam = CameraModel.from_fov(W, H, hfov_deg=F)
        a = aim_at(cam, (u, v))
        ests = estimate_distances(cam, BBox.from_corners(x1, y1, x2, y2),
                                  {"left_eye": (lx, ly), "right_eye": (rx, ry)}, None, DistanceConfig())
        by = {e.method: e.distance_m for e in ests}
        assert r[0] == pytest.approx(a.yaw_deg, abs=1e-3)
        assert r[1] == pytest.approx(a.pitch_deg, abs=1e-3)
        assert r[2] == pytest.approx(by["face_width"], rel=1e-3)
        assert r[3] == pytest.approx(by["ipd"], rel=1e-3)
        assert r[4] == pytest.approx(fuse(pick_two(ests)), rel=1e-3)
        assert r[5] == pytest.approx(grove.fx, rel=1e-4)
        assert r[6] == pytest.approx(grove.hfov_deg, rel=1e-4)


def _run_sim(built, name, script):
    out = subprocess.run([os.path.join(built, name)], input=script, capture_output=True, text=True,
                         check=True, cwd=built)
    return [json.loads(ln) for ln in out.stdout.strip().splitlines()]


def test_sketch_face_model(built):
    lines = _run_sim(built, "sim_face", "B 96 96 30 36 90 0\nB 150 60 30 36 90 0\nE\nS INFO\n")
    assert lines[0]["boot"]["w"] == 192
    assert lines[1]["target"] == "face" and abs(lines[1]["yaw_deg"]) < 1e-3
    assert set(lines[1]["distances"]) == {"face_width", "face_height"}
    assert lines[2]["yaw_deg"] > 0 and lines[2]["pitch_deg"] > 0   # moved right and up
    assert lines[3]["cmd"]["valid"] is False
    assert "cam" in lines[-1]


def test_sketch_pose_model_uses_ipd(built):
    lines = _run_sim(built, "sim_pose", "K 96 100 60 120 90  96 70 90  88 64 90  104 64 90\n")
    d = lines[1]
    assert "ipd" in d["distances"] and "body_height" in d["distances"]
    cam = CameraModel.from_fov(640, 480, dfov_deg=62).for_model_input(192, 192)
    ipd_py = estimate_distances(cam, None, {"left_eye": (88, 64), "right_eye": (104, 64)}, None,
                                DistanceConfig())[0].distance_m
    assert d["distances"]["ipd"] == pytest.approx(ipd_py, rel=1e-3)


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
    assert sp[-1].yaw_rate == 0                     # target lost -> stop turning
    gp = [x for x in msgs if x.get_type() == "GIMBAL_MANAGER_SET_PITCHYAW"]
    assert gp[0].pitch_rate > 0 and math.isnan(gp[0].pitch)
