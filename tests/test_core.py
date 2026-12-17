import json
import math

import pytest

from facetrack import (AimController, BBox, CameraModel, ControlConfig, Detection,
                       FaceTrackPipeline, PipelineConfig)
from facetrack.geometry import DistanceConfig, aim_at, estimate_distances, fuse
from facetrack.sscma import iter_json_objects, parse_invoke


def synth_face(cam, X, Y, Z, width_m=0.15, ipd_m=0.063, height_m=0.2):
    """Project a face at camera-frame position (X right, Y down, Z fwd), metres,
    turned to look at the camera (feature spans are perpendicular to the line of sight)."""
    n = math.sqrt(X * X + Y * Y + Z * Z)
    p = (X / n, Y / n, Z / n)

    def perp(axis):
        d = sum(a * b for a, b in zip(axis, p))
        v = [a - d * b for a, b in zip(axis, p)]
        m = math.sqrt(sum(c * c for c in v))
        return [c / m for c in v]

    ex, ey = perp((1, 0, 0)), perp((0, 1, 0))

    def proj(off, e):
        x, y, z = (c + off * k for c, k in zip((X, Y, Z), e))
        return (cam.cx + cam.fx * x / z, cam.cy + cam.fy * y / z)

    l, r = proj(-width_m / 2, ex), proj(width_m / 2, ex)
    t, b = proj(-height_m / 2, ey), proj(height_m / 2, ey)
    c = proj(0, ex)
    box = BBox.from_center(c[0], c[1], r[0] - l[0], b[1] - t[1])
    lm = {"left_eye": proj(-ipd_m / 2, ex), "right_eye": proj(ipd_m / 2, ex)}
    return Detection(box, 0.95, "face", lm)


# ---------------------------------------------------------------- camera
def test_fov_roundtrip():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    assert cam.hfov_deg == pytest.approx(70, abs=1e-9)
    assert cam.fx == pytest.approx(cam.fy)


def test_dfov():
    cam = CameraModel.from_fov(1920, 1080, dfov_deg=78)
    diag = math.hypot(1920, 1080) / 2
    assert math.degrees(2 * math.atan(diag / cam.fx)) == pytest.approx(78)


def test_sensor_specs_match_fov():
    # OV5647: 3.674 mm wide active area, 3.6 mm lens
    cam = CameraModel.from_sensor(2592, 1944, 3.6, 3.674)
    assert cam.hfov_deg == pytest.approx(2 * math.degrees(math.atan(3.674 / 2 / 3.6)))
    pp = CameraModel.from_pixel_pitch(2592, 1944, 3.6, 1.4)
    assert pp.fx == pytest.approx(cam.fx, rel=0.02)  # 2592*1.4um = 3.63mm vs 3.674mm active area


def test_scaled_keeps_fov_and_crop_narrows():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    s = cam.scaled(320, 240)
    assert s.hfov_deg == pytest.approx(60)
    sq = cam.for_model_input(240, 240)
    assert sq.width == 240 and sq.cx == pytest.approx(120)
    assert sq.vfov_deg == pytest.approx(cam.vfov_deg)   # crop keeps full height
    assert sq.hfov_deg < cam.hfov_deg


def test_known_face_calibration():
    cam = CameraModel.from_known_face(1280, 720, face_px=150, distance_m=1.0, face_width_m=0.15)
    assert cam.fx == pytest.approx(1000)


def test_dict_and_json(tmp_path):
    cam = CameraModel(640, 480, 500, 505, 321, 239, (0.1, -0.05, 0, 0, 0), "x")
    p = tmp_path / "c.json"
    cam.save_json(str(p))
    back = CameraModel.from_calibration(str(p))
    assert back == cam
    spec = CameraModel.from_dict({"width": 640, "height": 480, "focal_mm": 3.6, "sensor_w_mm": 3.674})
    assert spec.hfov_deg == pytest.approx(54.07, abs=0.05)
    opencv_style = CameraModel.from_dict({"width": 640, "height": 480,
                                          "camera_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                                          "dist_coeffs": [[0.1, 0, 0, 0, 0]]})
    assert opencv_style.fx == 500 and opencv_style.dist[0] == 0.1


def test_undistort_inverts_distortion():
    cam = CameraModel(640, 480, 400, 400, 320, 240, (-0.3, 0.1, 0.001, -0.001, 0.0))
    x, y = 0.4, -0.3
    k1, k2, p1, p2, k3 = cam.dist
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    ux, uy = cam.undistort_point(cam.cx + cam.fx * xd, cam.cy + cam.fy * yd)
    assert ux == pytest.approx(x, abs=1e-5) and uy == pytest.approx(y, abs=1e-5)


# ---------------------------------------------------------------- geometry
def test_aim_center_is_zero():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    a = aim_at(cam, (320, 240))
    assert a.yaw_deg == pytest.approx(0) and a.pitch_deg == pytest.approx(0)
    assert a.direction == "centered"


def test_aim_signs_and_exact_angles():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    # right edge of the image is exactly half the HFOV to the right
    assert aim_at(cam, (640, 240)).yaw_deg == pytest.approx(30)
    a = aim_at(cam, (100, 50))   # upper-left
    assert a.yaw_deg < 0 and a.pitch_deg > 0
    assert "left" in a.direction and "up" in a.direction


def test_aim_yaw_then_pitch_is_exact():
    """Rotating the camera by (yaw, pitch) must put the target on the optical axis."""
    cam = CameraModel.from_fov(640, 480, hfov_deg=90)
    X, Y, Z = 1.2, -0.7, 2.0         # target, camera frame (y down)
    u, v = cam.cx + cam.fx * X / Z, cam.cy + cam.fy * Y / Z
    a = aim_at(cam, (u, v))
    yaw, pitch = math.radians(a.yaw_deg), math.radians(a.pitch_deg)
    # undo yaw about the y axis, then pitch about the new x axis
    x1 = math.cos(yaw) * X - math.sin(yaw) * Z
    z1 = math.sin(yaw) * X + math.cos(yaw) * Z
    y2 = math.cos(pitch) * Y + math.sin(pitch) * z1
    assert x1 == pytest.approx(0, abs=1e-9) and y2 == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("X,Y,Z", [(0, 0, 1.0), (0, 0, 3.0), (0.8, 0.3, 2.0), (-1.5, -0.5, 4.0)])
def test_distance_methods_recover_truth(X, Y, Z):
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    det = synth_face(cam, X, Y, Z)
    truth = math.sqrt(X * X + Y * Y + Z * Z)
    ests = {e.method: e.distance_m for e in estimate_distances(cam, det.bbox, det.landmarks, None, DistanceConfig())}
    assert ests["face_width"] == pytest.approx(truth, rel=0.02)
    assert ests["ipd"] == pytest.approx(truth, rel=0.02)


def test_body_height_and_clipping():
    cam = CameraModel.from_fov(1280, 720, vfov_deg=50)
    Z = 6.0
    top, bot = cam.cy + cam.fy * (-1.0) / Z, cam.cy + cam.fy * 0.7 / Z
    person = BBox(600, top, 80, bot - top)
    e = estimate_distances(cam, None, {}, person, DistanceConfig())
    assert e[0].method == "body_height"
    assert e[0].distance_m == pytest.approx(math.sqrt(Z ** 2 + 0.15 ** 2), rel=0.03)
    clipped = BBox(600, 0, 80, 500)
    assert estimate_distances(cam, None, {}, clipped, DistanceConfig()) == []


def test_fuse_weights_better_methods():
    from facetrack.types import DistanceEstimate as D
    f = fuse([D("a", 2.0, 0.1), D("b", 3.0, 0.5)])
    assert 2.0 < f < 2.2
    assert fuse([]) is None


# ---------------------------------------------------------------- pipeline
def run(pipe, frames):
    res = None
    for i, dets in enumerate(frames):
        res = pipe.process(dets, i * 0.033)
    return res


def test_pipeline_single_face_two_distances():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    pipe = FaceTrackPipeline(cam)
    det = synth_face(cam, 0.3, -0.1, 2.0)
    res = run(pipe, [[det]] * 3)
    assert len(res.faces) == 1
    f = res.faces[0]
    assert {e.method for e in f.distances} == {"face_width", "face_height", "ipd"}
    assert f.distance_size_m is not None and f.distance_ground_m is None   # no pose given
    assert f.distance_m == pytest.approx(math.sqrt(0.3 ** 2 + 0.1 ** 2 + 4), rel=0.03)
    assert res.target.yaw_deg == pytest.approx(math.degrees(math.atan2(0.15, 1)), abs=0.3)
    assert res.target.pitch_deg > 0
    json.dumps(res.to_dict())  # serialisable for ROS / logging


def test_pipeline_group_box_center_and_sticky():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    a = synth_face(cam, -0.5, 0, 2.0)
    b = synth_face(cam, 0.5, 0, 1.5)
    g = FaceTrackPipeline(cam, PipelineConfig(mode="group"))
    res = run(g, [[a, b]] * 3)
    assert res.group.count == 2 and res.target_kind == "group"
    # aims at the middle of the box around everyone, not the average of face centres
    gb = a.bbox.union(b.bbox)
    assert res.group.bbox.x <= min(a.bbox.x, b.bbox.x) + 1 and res.group.bbox.x2 >= max(a.bbox.x2, b.bbox.x2) - 1
    assert res.target.center_px[0] == pytest.approx(gb.center[0], abs=1)
    assert res.target.center_px[1] == pytest.approx(gb.center[1], abs=1)

    s = FaceTrackPipeline(cam, PipelineConfig(mode="follow"))
    res = run(s, [[a, b]] * 3)
    first = res.target_kind
    # b (larger, closer) is picked first; it stays locked even when a gets bigger
    a_big = synth_face(cam, -0.5, 0, 1.0)
    res = run(s, [[a_big, b]] * 2)
    assert res.target_kind == first


def test_pipeline_person_only_guesses_face():
    cam = CameraModel.from_fov(640, 480, vfov_deg=50)
    person = Detection(BBox(300, 60, 60, 360), 0.8, "person")
    res = run(FaceTrackPipeline(cam), [[person]] * 3)
    f = res.faces[0]
    assert f.derived_from_person
    assert [e.method for e in f.distances] == ["body_height"]
    assert f.bbox.center[1] < 60 + 360 * 0.15


def test_pipeline_pose_keypoints_give_ipd():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    face = synth_face(cam, 0, 0, 2.0)
    person = Detection(BBox(250, 150, 140, 330), 0.9, "person", face.landmarks)
    res = run(FaceTrackPipeline(cam), [[person]] * 3)
    f = res.faces[0]
    assert not f.derived_from_person
    assert "ipd" in [e.method for e in f.distances]
    assert f.distance_m == pytest.approx(2.0, rel=0.05)


def test_face_inside_person_gets_body_method():
    cam = CameraModel.from_fov(1280, 720, vfov_deg=55)
    Z = 5.0
    face = synth_face(cam, 0, -0.85, Z)
    top, bot = cam.cy + cam.fy * (-0.95) / Z, cam.cy + cam.fy * 0.75 / Z
    person = Detection(BBox(face.bbox.x - 40, top, face.bbox.w + 80, bot - top), 0.9, "person")
    pipe = FaceTrackPipeline(cam, PipelineConfig())
    res = run(pipe, [[face, person]] * 3)
    assert len(res.faces) == 1
    assert {"face_width", "ipd", "body_height"} <= {e.method for e in res.faces[0].distances}


# ---------------------------------------------------------------- control
def test_controller_deadband_limits_and_timeout():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    ctl = AimController(ControlConfig(kp_yaw=2, kd_yaw=0, max_yaw_rate_dps=40, deadband_deg=2))
    assert ctl.update(aim_at(cam, (321, 240)), None, 0).yaw_rate_dps == 0
    c = ctl.update(aim_at(cam, (640, 240)), None, 0.1)   # 30 deg right
    assert c.valid and c.yaw_rate_dps == 40
    assert not ctl.update(None, None, 0.2).valid


def test_controller_follow_distance_only_in_follow_mode():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    ctl = AimController(ControlConfig(follow_distance_m=3.0, kp_distance=0.5, max_speed_mps=1.0, max_accel_mps2=0))
    c = (320, 240)
    assert ctl.update(aim_at(cam, c), 4.0, 0, "follow").forward_mps == pytest.approx(0.5)
    assert ctl.update(aim_at(cam, c), 1.0, 0.1, "follow").forward_mps == pytest.approx(-1.0)
    for mode in ("tripod", "group"):   # rotate + up/down only
        assert ctl.update(aim_at(cam, c), 10.0, 0.2, mode).forward_mps == 0


def test_controller_follows_slowly():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    ctl = AimController(ControlConfig(follow_distance_m=3.0, max_speed_mps=0.5, max_accel_mps2=0.5))
    speeds = [ctl.update(aim_at(cam, (320, 240)), 10.0, i * 0.1, "follow").forward_mps for i in range(15)]
    assert speeds[0] == 0 and speeds[1] == pytest.approx(0.05)     # ramps up gently
    assert max(speeds) == pytest.approx(0.5)                        # never faster than the follow speed


def test_controller_climbs_instead_of_tilting():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    up = aim_at(cam, (320, 40))                                     # person above centre
    c = AimController(ControlConfig(max_accel_mps2=0)).update(up, None, 0, "tripod")
    assert c.climb_mps > 0 and c.pitch_rate_dps == 0 and c.forward_mps == 0
    g = AimController(ControlConfig(vertical="gimbal")).update(up, None, 0, "tripod")
    assert g.pitch_rate_dps > 0 and g.climb_mps == 0


def test_controller_searches_when_follow_target_lost():
    cam = CameraModel.from_fov(640, 480, hfov_deg=60)
    ctl = AimController(ControlConfig(search_yaw_dps=20, lost_timeout_s=0.5))
    ctl.update(aim_at(cam, (500, 240)), 4.0, 0.0, "follow")
    assert not ctl.update(None, None, 0.2, "follow", search_dir=1).searching   # brief dropout: wait
    c = ctl.update(None, None, 1.0, "follow", search_dir=-1)
    assert c.valid and c.searching and c.yaw_rate_dps == -20 and c.forward_mps == pytest.approx(0, abs=0.5)
    assert not ctl.update(None, None, 1.0, "tripod", search_dir=-1).valid      # tripod never searches


def test_follow_mode_ignores_other_people_and_reacquires_by_clothes():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    red, blue = (0.8, 0.1, 0.1, 0.0), (0.0, 0.1, 0.1, 0.8)
    me = Detection(BBox(300, 300, 80, 100), 0.9, appearance=red)
    pipe = FaceTrackPipeline(cam, PipelineConfig(mode="follow"))
    res = run(pipe, [[me]] * 3)
    mine = res.target_kind
    # a bigger, closer stranger walks in: still following me
    stranger = Detection(BBox(800, 250, 160, 200), 0.9, appearance=blue)
    res = run(pipe, [[me, stranger]] * 3)
    assert res.target_kind == mine
    # I leave: lost (search towards where I was: left of centre), stranger is NOT followed
    for i in range(15):
        res = pipe.process([stranger], 10 + i * 0.1)
    assert res.target_kind == "lost" and res.search_dir == -1 and res.target is None
    # I come back somewhere else (new track id): recognised by my clothes
    back = Detection(BBox(1000, 320, 80, 100), 0.9, appearance=red)
    res = run(pipe, [[stranger, back]] * 3)
    assert res.target is not None and res.target.center_px[0] > 1000
    # reset: the next person seen becomes the new one
    pipe.reset_lock()
    res = run(pipe, [[stranger]] * 2)
    assert res.target is not None and res.target.center_px[0] > 800


def test_follow_without_clothes_info_relocks_only_when_alone():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    me = Detection(BBox(300, 300, 80, 100), 0.9)
    a, b = Detection(BBox(700, 300, 80, 100), 0.9), Detection(BBox(1000, 300, 80, 100), 0.9)
    pipe = FaceTrackPipeline(cam, PipelineConfig(mode="follow"))
    run(pipe, [[me]] * 3)
    for i in range(15):
        res = pipe.process([a, b], 10 + i * 0.1)
    assert res.target_kind == "lost"
    res = run(pipe, [[b]] * 15)
    assert res.target is not None


# ---------------------------------------------------------------- sscma
def test_parse_sscma_boxes_are_centers():
    msg = {"type": 1, "name": "INVOKE", "code": 0,
           "data": {"count": 8, "perf": [8, 365, 0], "boxes": [[87, 83, 77, 65, 70, 0]]}}
    dets, res = parse_invoke(msg)
    assert res is None
    d = dets[0]
    assert d.label == "face" and d.score == pytest.approx(0.7)
    assert d.bbox.center == (87, 83) and d.bbox.w == 77


def test_parse_sscma_keypoints():
    msg = {"name": "INVOKE", "data": {"resolution": [192, 192], "keypoints": [
        [[96, 100, 40, 90, 88, 0], [[95, 70, 90, 0], [90, 66, 80, 1], [100, 66, 85, 2], [86, 68, 10, 3]]]]}}
    dets, res = parse_invoke(msg, {0: "person"})
    assert res == (192, 192)
    lm = dets[0].landmarks
    assert set(lm) == {"nose", "left_eye", "right_eye"}   # low-score ear dropped


def test_iter_json_objects_handles_noise_and_partials():
    buf = '\r{"a": 1}\n junk \r{"b": "x}y"}\n\r{"c": [1,'
    objs = list(iter_json_objects(buf))
    assert [o for o, _ in objs] == [{"a": 1}, {"b": "x}y"}]
    assert buf[objs[-1][1]:].strip().startswith('{"c"')


def test_csv_row_matches_header():
    from facetrack.cli.common import CSV_FIELDS, csv_row
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    pipe = FaceTrackPipeline(cam)
    res = run(pipe, [[synth_face(cam, 0.3, 0, 2.0)]] * 3)
    cmd = AimController().update(res.target, res.target_distance_m, 0.1)
    row = dict(zip(CSV_FIELDS, csv_row(res, cmd)))
    assert len(csv_row(res, cmd)) == len(CSV_FIELDS)
    assert row["cue_ipd_m"] != "" and row["cue_face_width_m"] != "" and row["method2_ground_m"] == ""
    assert row["distance_m"] == pytest.approx(2.02, rel=0.03) and row["yaw_deg"] > 0
    empty = pipe.process([], 1.0)
    assert dict(zip(CSV_FIELDS, csv_row(empty)))["distance_m"] == ""


# ---------------------------------------------------------------- method 2: ground plane
from facetrack.geometry import CameraPose, depression_deg, ground_plane_distance, pose_from_flight_controller  # noqa: E402


def _project_world(cam, pose, X, Z, h_point):
    """Pixel of a world point X right, Z forward (horizontal), at height h_point,
    seen by a camera at pose.height_m tilted down by pose.tilt_down_deg (roll 0)."""
    dy = pose.height_m - h_point              # how far below the camera (level frame, + down)
    t = math.radians(pose.tilt_down_deg)
    yc = dy * math.cos(t) - Z * math.sin(t)
    zc = dy * math.sin(t) + Z * math.cos(t)
    return (cam.cx + cam.fx * X / zc, cam.cy + cam.fy * yc / zc)


@pytest.mark.parametrize("H,tilt,X,Z", [(5.0, 20.0, 0.0, 10.0), (3.0, 0.0, 1.0, 10.0), (10.0, 35.0, -2.0, 12.0)])
def test_ground_plane_from_feet(H, tilt, X, Z):
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    pose = CameraPose(H, tilt)
    feet = _project_world(cam, pose, X, Z, 0.0)
    head = _project_world(cam, pose, X, Z, 1.75)
    face = _project_world(cam, pose, X, Z, 1.6)
    person = BBox.from_corners(feet[0] - 20, head[1], feet[0] + 20, feet[1])
    est, ground = ground_plane_distance(cam, pose, face, person, DistanceConfig())
    assert est.method == "ground_plane"
    assert ground == pytest.approx(math.hypot(X, Z), rel=0.01)
    assert est.distance_m == pytest.approx(math.sqrt(X * X + Z * Z + (H - 1.6) ** 2), rel=0.01)


def test_ground_plane_face_fallback_and_limits():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    pose = CameraPose(8.0, 30.0)
    face = _project_world(cam, pose, 0, 9.0, 1.6)
    est, ground = ground_plane_distance(cam, pose, face, None, DistanceConfig())
    assert est.method == "ground_plane_face" and ground == pytest.approx(9.0, rel=0.01)
    # camera at face height: no geometry to work with
    assert ground_plane_distance(cam, CameraPose(1.6, 0), (640, 360), None, DistanceConfig()) == (None, None)
    # no pose at all
    assert ground_plane_distance(cam, None, (640, 360), None, DistanceConfig()) == (None, None)


def test_ground_sigma_grows_at_shallow_angles():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    near = ground_plane_distance(cam, CameraPose(5, 30), (640, 360), BBox(620, 200, 40, 160), DistanceConfig())[0]
    far = ground_plane_distance(cam, CameraPose(5, 3), (640, 360), BBox(620, 200, 40, 162), DistanceConfig())[0]
    assert far.rel_sigma > near.rel_sigma


def test_roll_is_compensated():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    level = depression_deg(cam, (900, 500), CameraPose(5, 10, 0))
    # rotating the image by the roll angle about the centre must give the same depression
    r = math.radians(15)
    x, y = 900 - cam.cx, 500 - cam.cy
    u2, v2 = cam.cx + x * math.cos(r) + y * math.sin(r), cam.cy - x * math.sin(r) + y * math.cos(r)
    assert depression_deg(cam, (u2, v2), CameraPose(5, 10, 15)) == pytest.approx(level, abs=1e-6)


def test_pose_from_flight_controller():
    p = pose_from_flight_controller(10, body_pitch_deg=-5, body_roll_deg=3, mount_tilt_down_deg=20)
    assert (p.tilt_down_deg, p.roll_deg) == (25, 3)   # nose down 5 deg adds to the mount tilt
    g = pose_from_flight_controller(10, -5, 3, 20, gimbal_pitch_deg=-40)
    assert (g.tilt_down_deg, g.roll_deg) == (40, 0)
    assert pose_from_flight_controller(None) is None


def test_pipeline_two_independent_methods_agree():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    pose = CameraPose(4.0, 15.0)
    X, Z = 0.5, 8.0
    feet = _project_world(cam, pose, X, Z, 0.0)
    head = _project_world(cam, pose, X, Z, 1.70)
    face_c = _project_world(cam, pose, X, Z, 1.6)
    truth = math.sqrt(X * X + Z * Z + (4.0 - 1.6) ** 2)
    # face box sized for a 0.15 m face at that slant range
    w = 2 * cam.fx * math.tan(math.atan(0.075 / truth))
    face = Detection(BBox.from_center(face_c[0], face_c[1], w, w * 1.33), 0.9, "face")
    person = Detection(BBox.from_corners(feet[0] - 30, head[1], feet[0] + 30, feet[1]), 0.9, "person")
    pipe = FaceTrackPipeline(cam, PipelineConfig(default_pose=pose))
    res = run(pipe, [[face, person]] * 3)
    f = res.faces[0]
    assert f.distance_ground_m == pytest.approx(truth, rel=0.02)
    assert f.distance_size_m == pytest.approx(truth, rel=0.1)
    assert res.target_distance_size_m == f.distance_size_m and res.target_distance_ground_m == f.distance_ground_m
    assert min(f.distance_size_m, f.distance_ground_m) <= f.distance_m <= max(f.distance_size_m, f.distance_ground_m)
    # rangefinder on target joins in; off target it's ignored
    res2 = pipe.process([face, person], 1.0, rangefinder_m=truth)
    assert res2.faces[0].distance_range_m is None   # target is off-centre, outside the 5 deg beam


def test_group_aims_at_box_center_not_centroid():
    cam = CameraModel.from_fov(1280, 720, hfov_deg=70)
    # three people: two close together on the left, one on the right
    dets = [Detection(BBox(100, 300, 60, 60), 0.9), Detection(BBox(180, 300, 60, 60), 0.9),
            Detection(BBox(900, 200, 120, 140), 0.9)]
    res = run(FaceTrackPipeline(cam, PipelineConfig(mode="group")), [dets] * 3)
    assert res.target.center_px == pytest.approx(((100 + 1020) / 2, (200 + 360) / 2), abs=0.5)


def test_appearance_signature_tells_clothes_apart():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from facetrack.appearance import add_signatures
    from facetrack.pipeline import appearance_similarity as sim
    img = np.zeros((480, 640, 3), np.uint8)
    img[200:480, 100:250] = (0, 0, 200)      # red shirt
    img[200:480, 400:550] = (200, 50, 0)     # blue shirt
    a, b, c = (Detection(BBox(x, y, 70, 90)) for x, y in ((140, 100), (440, 100), (150, 110)))
    add_signatures(img, [a, b, c])
    assert sim(a.appearance, c.appearance) > 0.9 > 0.1 > sim(a.appearance, b.appearance)
