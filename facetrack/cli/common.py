"""Shared CLI helpers: build a CameraModel from whatever specs the user gives."""

from __future__ import annotations

import argparse
import json
from typing import Optional

from ..camera import PRESETS, CameraModel
from ..control import ControlConfig
from ..geometry import DistanceConfig
from ..pipeline import TARGET_MODES, PipelineConfig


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
    g.add_argument("--target", default="sticky", choices=TARGET_MODES,
                   help="what to aim at: sticky (same person), group (centroid), largest, closest")
    g.add_argument("--face-width-m", type=float, default=DistanceConfig.face_width_m)
    g.add_argument("--ipd-m", type=float, default=DistanceConfig.ipd_m)
    g.add_argument("--person-height-m", type=float, default=DistanceConfig.person_height_m)
    g.add_argument("--all-methods", action="store_true", help="report every distance method, not just the best two")
    g.add_argument("--hold-distance", type=float, help="controller: try to stay this many metres away")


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
    cfg = PipelineConfig(target_mode=a.target, report_all_methods=a.all_methods)
    cfg.distance.face_width_m = a.face_width_m
    cfg.distance.ipd_m = a.ipd_m
    cfg.distance.person_height_m = a.person_height_m
    return cfg


def control_config_from_args(a) -> ControlConfig:
    return ControlConfig(hold_distance_m=a.hold_distance)


def result_json(res, cmd=None) -> str:
    def r(x):
        return round(x, 3) if isinstance(x, float) else x
    out = {
        "t": r(res.timestamp),
        "n": len(res.faces),
        "target": res.target_kind,
        "yaw_deg": r(res.target.yaw_deg) if res.target else None,
        "pitch_deg": r(res.target.pitch_deg) if res.target else None,
        "direction": res.target.direction if res.target else None,
        "distance_m": r(res.target_distance_m),
        "faces": [{
            "id": f.track_id,
            "center": [r(f.aim.center_px[0]), r(f.aim.center_px[1])],
            "offset_px": [r(f.aim.offset_px[0]), r(f.aim.offset_px[1])],
            "yaw_deg": r(f.aim.yaw_deg), "pitch_deg": r(f.aim.pitch_deg),
            "distances": {e.method: r(e.distance_m) for e in f.distances},
            "distance_m": r(f.distance_m),
            "guessed": f.derived_from_person,
        } for f in res.faces],
    }
    if res.group and res.group.count > 1:
        out["group"] = {"count": res.group.count, "yaw_deg": r(res.group.aim.yaw_deg),
                        "pitch_deg": r(res.group.aim.pitch_deg), "distance_m": r(res.group.distance_m)}
    if cmd is not None:
        out["cmd"] = {"valid": cmd.valid, "yaw_rate_dps": r(cmd.yaw_rate_dps),
                      "pitch_rate_dps": r(cmd.pitch_rate_dps), "forward_mps": r(cmd.forward_mps)}
    return json.dumps(out, ensure_ascii=False)


# ------------------------------------------------------------------ outputs
CSV_FIELDS = ["t", "n_faces", "target", "distance_m", "yaw_deg", "pitch_deg", "offset_x_px", "offset_y_px",
              "dist_method1", "dist1_m", "dist_method2", "dist2_m",
              "cmd_valid", "yaw_rate_dps", "pitch_rate_dps", "forward_mps"]


def add_output_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("outputs")
    g.add_argument("--json", action="store_true", help="print one JSON line per frame to stdout")
    g.add_argument("--csv", help="log one row per frame to this CSV file (open in Excel / plot later)")
    g.add_argument("--udp", help="send each frame's JSON line to HOST:PORT over UDP (e.g. 127.0.0.1:5005)")


def csv_row(res, cmd=None) -> list:
    t = res.target
    sel = None
    if res.target_kind.startswith("face:"):
        tid = int(res.target_kind.split(":")[1])
        sel = next((f for f in res.faces if f.track_id == tid), None)
    ests = (sel.distances if sel else [])[:2] + [None, None]
    def r(x):
        return "" if x is None else (round(x, 4) if isinstance(x, float) else x)
    return [r(res.timestamp), len(res.faces), res.target_kind, r(res.target_distance_m),
            r(t.yaw_deg if t else None), r(t.pitch_deg if t else None),
            r(t.offset_px[0] if t else None), r(t.offset_px[1] if t else None),
            ests[0].method if ests[0] else "", r(ests[0].distance_m if ests[0] else None),
            ests[1].method if ests[1] else "", r(ests[1].distance_m if ests[1] else None),
            int(cmd.valid) if cmd else "", r(cmd.yaw_rate_dps if cmd else None),
            r(cmd.pitch_rate_dps if cmd else None), r(cmd.forward_mps if cmd else None)]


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

    def emit(self, res, cmd=None) -> None:
        line = result_json(res, cmd)
        if self.json:
            print(line, flush=True)
        if self.udp:
            sock, addr = self.udp
            try:
                sock.sendto(line.encode(), addr)
            except OSError:
                pass
        if self.csv:
            self.csv.writerow(csv_row(res, cmd))
            self.csv_file.flush()

    def close(self) -> None:
        if self.csv_file:
            self.csv_file.close()
