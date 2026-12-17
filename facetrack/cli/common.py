"""Shared CLI helpers: build a CameraModel from whatever specs the user gives."""

from __future__ import annotations

import argparse
import json
from typing import Optional

from ..camera import PRESETS, CameraModel
from ..control import ControlConfig
from ..geometry import CameraPose, DistanceConfig
from ..pipeline import MODES, PipelineConfig


def add_camera_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("camera specs (pick one; priority top to bottom)")
    g.add_argument("--calib", help="calibration file (.json from facetrack-calibrate, or OpenCV .yaml)")
    g.add_argument("--focal-mm", type=float, help="lens focal length in mm (with --sensor-w-mm or --pixel-um)")
    g.add_argument("--sensor-w-mm", type=float, help="active sensor width in mm")
    g.add_argument("--sensor-h-mm", type=float, help="active sensor height in mm")
    g.add_argument("--pixel-um", type=float, help="pixel pitch in micrometres (at the output resolution)")
    g.add_argument("--hfov", type=float, help="horizontal field of view, degrees")
    g.add_argument("--vfov", type=float, help="vertical field of view, degrees")
    g.add_argument("--dfov", type=float, help="diagonal field of view, degrees")
    g.add_argument("--preset", default="generic_webcam", choices=sorted(PRESETS),
                   help="fallback when nothing else is given (default: generic_webcam)")


def add_pipeline_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("tracking / distance")
    g.add_argument("--mode", default="tripod", choices=MODES + ("sticky", "largest", "closest", "pointed"),
                   help="follow: lock on the first person and follow them (moves, searches when lost); "
                        "tripod: one person, turn + up/down only, hand gestures on; "
                        "group: fit everyone, turn + up/down only, open-palm photo on")
    g.add_argument("--target", dest="mode", help=argparse.SUPPRESS)   # old name
    g.add_argument("--face-width-m", type=float, default=DistanceConfig.face_width_m)
    g.add_argument("--ipd-m", type=float, default=DistanceConfig.ipd_m)
    g.add_argument("--person-height-m", type=float, default=DistanceConfig.person_height_m)
    g = ap.add_argument_group("method 2 (ground plane): camera height + tilt")
    g.add_argument("--cam-height", type=float,
                   help="camera height above the ground the people stand on, metres (e.g. 0.75 laptop on a desk)")
    g.add_argument("--cam-tilt", type=float, default=0.0, help="camera tilt below horizontal, degrees (0 = level)")
    g.add_argument("--cam-roll", type=float, default=0.0, help="camera roll, degrees (+ = right side down)")
    g.add_argument("--mavlink", help="read height/attitude (and rangefinders) live from a flight controller or "
                                     "SITL, e.g. udp:127.0.0.1:14550 or /dev/ttyUSB0 (needs pymavlink)")
    g.add_argument("--mavlink-baud", type=int, default=57600, help="serial baud rate for --mavlink (e.g. 921600)")
    g.add_argument("--mount-tilt", type=float, default=0.0,
                   help="with --mavlink: fixed camera angle below the drone's nose, degrees")
    g = ap.add_argument_group("drone control")
    g.add_argument("--follow-distance", "--hold-distance", type=float, default=ControlConfig.follow_distance_m,
                   help="follow mode: stay this many metres from the person (default %(default)s)")
    g.add_argument("--follow-speed", type=float, default=ControlConfig.max_speed_mps,
                   help="follow mode: top speed, m/s (default %(default)s, slow)")
    g.add_argument("--accel", type=float, default=ControlConfig.max_accel_mps2,
                   help="how quickly speed may change, m/s^2 (smaller = smoother; default %(default)s)")
    g.add_argument("--search-yaw", type=float, default=ControlConfig.search_yaw_dps,
                   help="follow mode: turn at this many deg/s to look for a lost person (0 = don't)")
    g.add_argument("--vertical", default="climb", choices=["climb", "gimbal", "off"],
                   help="what up/down error does: climb/descend the drone (default), tilt a gimbal, or nothing")
    g.add_argument("--fly", action="store_true",
                   help="with --mavlink: SEND the commands to the flight controller (GUIDED mode). "
                        "Off by default: test with props off and in SITL first")


def camera_from_args(a, width: int, height: int) -> CameraModel:
    """Resolution comes from the real device; the optics come from the args."""
    if a.calib:
        cam = CameraModel.from_calibration(a.calib)
        if (cam.width, cam.height) != (width, height):
            print(f"[facetrack] calibration is {cam.width}x{cam.height}, stream is {width}x{height}: rescaling "
                  "(only valid if the stream is a plain resize of the calibrated mode)")
            cam = cam.scaled(width, height)
        return cam
    if a.focal_mm and a.sensor_w_mm:
        return CameraModel.from_sensor(width, height, a.focal_mm, a.sensor_w_mm, a.sensor_h_mm, "specs")
    if a.focal_mm and a.pixel_um:
        return CameraModel.from_pixel_pitch(width, height, a.focal_mm, a.pixel_um, name="specs")
    if a.hfov or a.vfov or a.dfov:
        return CameraModel.from_fov(width, height, a.hfov, a.vfov, a.dfov, "fov")
    p = dict(PRESETS[a.preset])
    if "dfov_deg" in p and p.get("resize_mode") != "crop":
        # FOV presets describe the lens; apply them to the real resolution directly.
        return CameraModel.from_fov(width, height, p.get("hfov_deg"), p.get("vfov_deg"), p.get("dfov_deg"), a.preset)
    return CameraModel.from_preset(a.preset, width, height)


def pipeline_config_from_args(a) -> PipelineConfig:
    cfg = PipelineConfig(mode=a.mode)
    if a.cam_height:
        cfg.default_pose = CameraPose(a.cam_height, a.cam_tilt, a.cam_roll)
    cfg.distance.face_width_m = a.face_width_m
    cfg.distance.ipd_m = a.ipd_m
    cfg.distance.person_height_m = a.person_height_m
    return cfg


def control_config_from_args(a) -> ControlConfig:
    return ControlConfig(follow_distance_m=a.follow_distance, max_speed_mps=a.follow_speed,
                         max_accel_mps2=a.accel, search_yaw_dps=a.search_yaw, vertical=a.vertical)


def result_json(res, cmd=None, gest=None, photo_path=None) -> str:
    def r(x):
        return round(x, 3) if isinstance(x, float) else x
    out = {
        "t": r(res.timestamp),
        "n": len(res.faces),
        "mode": res.mode,
        "target": res.target_kind,
        "yaw_deg": r(res.target.yaw_deg) if res.target else None,
        "pitch_deg": r(res.target.pitch_deg) if res.target else None,
        "direction": res.target.direction if res.target else None,
        "distance_m": r(res.target_distance_m),
        "method1_size_m": r(res.target_distance_size_m),
        "method2_ground_m": r(res.target_distance_ground_m),
        "faces": [{
            "id": f.track_id,
            "center": [r(f.aim.center_px[0]), r(f.aim.center_px[1])],
            "offset_px": [r(f.aim.offset_px[0]), r(f.aim.offset_px[1])],
            "yaw_deg": r(f.aim.yaw_deg), "pitch_deg": r(f.aim.pitch_deg),
            "distance_m": r(f.distance_m),
            "method1_size_m": r(f.distance_size_m),
            "method2_ground_m": r(f.distance_ground_m),
            "rangefinder_m": r(f.distance_range_m),
            "ground_distance_m": r(f.ground_distance_m),
            "cues": {e.method: r(e.distance_m) for e in f.distances},
            "guessed": f.derived_from_person,
        } for f in res.faces],
    }
    if res.group and res.group.count > 1:
        out["group"] = {"count": res.group.count, "yaw_deg": r(res.group.aim.yaw_deg),
                        "pitch_deg": r(res.group.aim.pitch_deg), "distance_m": r(res.group.distance_m)}
    if res.finger is not None:
        p = res.finger
        out["finger"] = {"px": [r(p.center_px[0]), r(p.center_px[1])], "yaw_deg": r(p.yaw_deg),
                         "pitch_deg": r(p.pitch_deg), "direction": p.direction}
    if res.search_dir:
        out["search"] = "right" if res.search_dir > 0 else "left"
    if gest is not None:
        out["gestures"] = [g for g in gest.gestures if g]
    if photo_path:
        out["photo"] = photo_path
    if cmd is not None:
        out["cmd"] = {"valid": cmd.valid, "yaw_rate_dps": r(cmd.yaw_rate_dps),
                      "pitch_rate_dps": r(cmd.pitch_rate_dps), "forward_mps": r(cmd.forward_mps),
                      "climb_mps": r(cmd.climb_mps), "searching": cmd.searching}
    return json.dumps(out, ensure_ascii=False)


# ------------------------------------------------------------------ outputs
CUE_FIELDS = ["face_width", "face_height", "ipd", "body_height", "ground_plane", "ground_plane_face", "rangefinder"]
CSV_FIELDS = (["t", "n_faces", "target", "distance_m", "method1_size_m", "method2_ground_m", "ground_distance_m",
               "yaw_deg", "pitch_deg", "offset_x_px", "offset_y_px"]
              + [f"cue_{c}_m" for c in CUE_FIELDS]
              + ["cam_height_m", "cam_tilt_deg", "cmd_valid", "yaw_rate_dps", "pitch_rate_dps", "forward_mps",
                 "climb_mps"])


def add_output_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("outputs")
    g.add_argument("--json", action="store_true", help="print one JSON line per frame to stdout")
    g.add_argument("--csv", help="log one row per frame to this CSV file (open in Excel / plot later)")
    g.add_argument("--udp", help="send each frame's JSON line to HOST:PORT over UDP (e.g. 127.0.0.1:5005)")


def csv_row(res, cmd=None, pose=None) -> list:
    t = res.target
    sel = None
    if res.target_kind.startswith("face:"):
        tid = int(res.target_kind.split(":")[1])
        sel = next((f for f in res.faces if f.track_id == tid), None)
    cues = {e.method: e.distance_m for e in sel.distances} if sel else {}

    def r(x):
        return "" if x is None else (round(x, 4) if isinstance(x, float) else x)
    return ([r(res.timestamp), len(res.faces), res.target_kind, r(res.target_distance_m),
             r(res.target_distance_size_m), r(res.target_distance_ground_m),
             r(sel.ground_distance_m if sel else None),
             r(t.yaw_deg if t else None), r(t.pitch_deg if t else None),
             r(t.offset_px[0] if t else None), r(t.offset_px[1] if t else None)]
            + [r(cues.get(c)) for c in CUE_FIELDS]
            + [r(pose.height_m if pose else None), r(pose.tilt_down_deg if pose else None),
               int(cmd.valid) if cmd else "", r(cmd.yaw_rate_dps if cmd else None),
               r(cmd.pitch_rate_dps if cmd else None), r(cmd.forward_mps if cmd else None),
               r(cmd.climb_mps if cmd else None)])


class Outputs:
    """Sends each frame to stdout (JSON), a CSV file and/or a UDP socket."""

    def __init__(self, a):
        import csv
        import socket
        self.json = a.json
        self.csv_file = self.csv = None
        if a.csv:
            self.csv_file = open(a.csv, "w", newline="")
            self.csv = csv.writer(self.csv_file)
            self.csv.writerow(CSV_FIELDS)
        self.udp = None
        if a.udp:
            host, port = a.udp.rsplit(":", 1)
            self.udp = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port)))

    def emit(self, res, cmd=None, pose=None, gres=None, photo=None) -> None:
        line = result_json(res, cmd, gres, photo)
        if self.json:
            print(line, flush=True)
        if self.udp:
            sock, addr = self.udp
            try:
                sock.sendto(line.encode(), addr)
            except OSError:
                pass
        if self.csv:
            self.csv.writerow(csv_row(res, cmd, pose))
            self.csv_file.flush()

    def close(self) -> None:
        if self.csv_file:
            self.csv_file.close()


def make_flight_link(a):
    if not getattr(a, "mavlink", None):
        return None
    from ..flightlink import FlightLink
    if getattr(a, "fly", False):
        import sys
        print("[facetrack] --fly: SENDING velocity/yaw commands to the flight controller (GUIDED mode only)",
              file=sys.stderr)
    return FlightLink(a.mavlink, mount_tilt_down_deg=a.mount_tilt, baud=getattr(a, "mavlink_baud", 57600),
                      fly=getattr(a, "fly", False))


def run_controller(ctl, res, now, link=None):
    """Command for this frame (and send it to the drone when --fly is on)."""
    cmd = ctl.update(res.target, res.target_distance_m, now, res.mode, res.search_dir)
    if link is not None:
        link.send_command(cmd)
    return cmd


def current_pose(a, cfg, link):
    """(pose, forward rangefinder) for this frame: live from the FC if connected, else the flags."""
    if link is not None:
        link.poll()
        return link.pose() or cfg.default_pose, link.forward_range_m()
    return cfg.default_pose, None
