"""Camera model: turns "camera specs" into pinhole intrinsics.

Every way of describing a camera ends up as the same thing: focal lengths in
pixels (fx, fy), a principal point (cx, cy), and optional lens distortion.
You can build a CameraModel from whichever specs you have:

* ``from_fov``          - resolution + horizontal / vertical / diagonal FOV
* ``from_sensor``       - resolution + lens focal length (mm) + sensor size (mm)
* ``from_pixel_pitch``  - resolution + lens focal length (mm) + pixel size (um)
* ``from_calibration``  - a JSON or OpenCV YAML file from a checkerboard calibration
* ``from_preset``       - a named camera in ``PRESETS``
* ``from_known_face``   - measure it yourself: a face of known width at a known distance

Webcams don't report their lens FOV, so the laptop app reads the resolution
from the device and combines it with one of the above (default: a generic
webcam preset).  Use ``scaled``/``cropped``/``for_model_input`` when the
detector sees a resized or cropped version of the sensor image.

Pure Python (``math`` only).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    # OpenCV order: k1, k2, p1, p2, k3 (any prefix is fine; empty = no distortion)
    dist: Tuple[float, ...] = field(default_factory=tuple)
    name: str = ""

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: Optional[float] = None,
        vfov_deg: Optional[float] = None,
        dfov_deg: Optional[float] = None,
        name: str = "",
    ) -> "CameraModel":
        """Build from field of view.  Give at least one of h/v/d FOV.

        With only one FOV, square pixels are assumed (fx == fy).
        """
        fx = fy = None
        if hfov_deg:
            fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        if vfov_deg:
            fy = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
        if fx is None and fy is None:
            if not dfov_deg:
                raise ValueError("need hfov_deg, vfov_deg or dfov_deg")
            diag = math.hypot(width, height)
            fx = fy = (diag / 2.0) / math.tan(math.radians(dfov_deg) / 2.0)
        fx = fx if fx is not None else fy
        fy = fy if fy is not None else fx
        return cls(width, height, fx, fy, width / 2.0, height / 2.0, (), name)

    @classmethod
    def from_sensor(
        cls,
        width: int,
        height: int,
        focal_mm: float,
        sensor_w_mm: float,
        sensor_h_mm: Optional[float] = None,
        name: str = "",
    ) -> "CameraModel":
        """Build from lens focal length and the *active* sensor size in mm.

        If the image is a crop of the sensor (common in video modes), pass the
        size of the cropped area, not the full sensor.
        """
        if sensor_h_mm is None:
            sensor_h_mm = sensor_w_mm * height / width
        fx = focal_mm * width / sensor_w_mm
        fy = focal_mm * height / sensor_h_mm
        return cls(width, height, fx, fy, width / 2.0, height / 2.0, (), name)

    @classmethod
    def from_pixel_pitch(
        cls, width: int, height: int, focal_mm: float, pixel_um: float,
        binning: float = 1.0, name: str = "",
    ) -> "CameraModel":
        f = focal_mm * 1000.0 / (pixel_um * binning)
        return cls(width, height, f, f, width / 2.0, height / 2.0, (), name)

    @classmethod
    def from_known_face(
        cls, width: int, height: int, face_px: float, distance_m: float,
        face_width_m: float = 0.150, name: str = "measured",
    ) -> "CameraModel":
        """Quick self-calibration: stand ``distance_m`` from the camera, facing it,
        near the image centre, and pass the detected face box width in pixels."""
        f = face_px * distance_m / face_width_m
        return cls(width, height, f, f, width / 2.0, height / 2.0, (), name)

    @classmethod
    def from_dict(cls, d: dict) -> "CameraModel":
        d = dict(d)
        if "camera_matrix" in d:  # calibration-style dict
            k = d.pop("camera_matrix")
            k = [v for row in k for v in row] if isinstance(k[0], (list, tuple)) else k
            d.update(fx=k[0], fy=k[4], cx=k[2], cy=k[5])
        if "dist_coeffs" in d:
            dc = d.pop("dist_coeffs")
            d["dist"] = tuple(float(v) for v in (dc[0] if dc and isinstance(dc[0], (list, tuple)) else dc))
        if "fx" not in d:  # spec-style dict
            w, h = int(d["width"]), int(d["height"])
            if "focal_mm" in d and "sensor_w_mm" in d:
                return cls.from_sensor(w, h, d["focal_mm"], d["sensor_w_mm"], d.get("sensor_h_mm"), d.get("name", ""))
            if "focal_mm" in d and "pixel_um" in d:
                return cls.from_pixel_pitch(w, h, d["focal_mm"], d["pixel_um"], d.get("binning", 1.0), d.get("name", ""))
            return cls.from_fov(w, h, d.get("hfov_deg"), d.get("vfov_deg"), d.get("dfov_deg"), d.get("name", ""))
        return cls(
            int(d["width"]), int(d["height"]), float(d["fx"]), float(d["fy"]),
            float(d.get("cx", d["width"] / 2.0)), float(d.get("cy", d["height"] / 2.0)),
            tuple(d.get("dist", ())), d.get("name", ""),
        )

    @classmethod
    def from_calibration(cls, path: str) -> "CameraModel":
        """Load a JSON file (ours) or an OpenCV FileStorage YAML/XML file."""
        if path.lower().endswith(".json"):
            with open(path) as f:
                return cls.from_dict(json.load(f))
        try:
            import cv2  # only needed for OpenCV's YAML/XML format
            import numpy as np  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Reading YAML/XML calibration needs opencv-python") from e
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        k = fs.getNode("camera_matrix").mat()
        dist = fs.getNode("distortion_coefficients").mat()
        if dist is None:
            dist = fs.getNode("dist_coeffs").mat()
        w = int(fs.getNode("image_width").real())
        h = int(fs.getNode("image_height").real())
        fs.release()
        return cls(w, h, float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]),
                   tuple(float(v) for v in (dist.ravel() if dist is not None else [])), path)

    @classmethod
    def from_preset(cls, name: str, width: Optional[int] = None, height: Optional[int] = None) -> "CameraModel":
        p = dict(PRESETS[name])
        p.pop("notes", None)
        cam = cls.from_dict(p)
        cam = replace(cam, name=name)
        if width and height and (width, height) != (cam.width, cam.height):
            cam = cam.for_model_input(width, height, mode=p.get("resize_mode", "crop"))
        return cam

    # ------------------------------------------------------------- transforms
    def scaled(self, new_w: int, new_h: int) -> "CameraModel":
        """Same view, different resolution (plain resize, aspect may change)."""
        sx, sy = new_w / self.width, new_h / self.height
        return replace(self, width=new_w, height=new_h, fx=self.fx * sx, fy=self.fy * sy,
                       cx=self.cx * sx, cy=self.cy * sy)

    def cropped(self, x0: float, y0: float, w: int, h: int) -> "CameraModel":
        return replace(self, width=w, height=h, cx=self.cx - x0, cy=self.cy - y0)

    def for_model_input(self, model_w: int, model_h: int, mode: str = "crop") -> "CameraModel":
        """Intrinsics of the image a detector actually sees.

        mode="crop":    centre-crop to the model's aspect ratio, then resize
                        (what most embedded pipelines and letterbox-free resizers do)
        mode="stretch": resize the whole frame, ignoring aspect ratio
        """
        if mode == "stretch":
            return self.scaled(model_w, model_h)
        target_aspect = model_w / model_h
        if self.width / self.height > target_aspect:
            cw, ch = int(round(self.height * target_aspect)), self.height
        else:
            cw, ch = self.width, int(round(self.width / target_aspect))
        c = self.cropped((self.width - cw) / 2.0, (self.height - ch) / 2.0, cw, ch)
        return c.scaled(model_w, model_h)

    # ---------------------------------------------------------------- queries
    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / (2 * self.fx)))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.height / (2 * self.fy)))

    def undistort_point(self, u: float, v: float) -> Tuple[float, float]:
        """Pixel -> normalised image coordinates (x, y) on the z=1 plane."""
        x = (u - self.cx) / self.fx
        y = (v - self.cy) / self.fy
        if not self.dist or not any(self.dist):
            return x, y
        k = list(self.dist) + [0.0] * (5 - len(self.dist))
        k1, k2, p1, p2, k3 = k[:5]
        x0, y0 = x, y
        for _ in range(8):  # fixed-point inversion of the Brown-Conrady model
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x = (x0 - dx) / radial
            y = (y0 - dy) / radial
        return x, y

    def ray(self, u: float, v: float) -> Tuple[float, float, float]:
        """Unit ray in camera frame (x right, y down, z forward)."""
        x, y = self.undistort_point(u, v)
        n = math.sqrt(x * x + y * y + 1.0)
        return (x / n, y / n, 1.0 / n)

    def angle_between(self, p1: Sequence[float], p2: Sequence[float]) -> float:
        """Angle (radians) subtended at the camera by two pixels."""
        a, b = self.ray(*p1), self.ray(*p2)
        dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
        return math.acos(dot)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dist"] = list(self.dist)
        d["hfov_deg"] = round(self.hfov_deg, 3)
        d["vfov_deg"] = round(self.vfov_deg, 3)
        return d

    def save_json(self, path: str) -> None:
        d = self.to_dict()
        d.pop("hfov_deg"); d.pop("vfov_deg")
        with open(path, "w") as f:
            json.dump(d, f, indent=2)


# Starting points.  FOV figures from vendors are often ambiguous (horizontal vs
# diagonal) - calibrate (cli/calibrate.py) or use from_known_face for real accuracy.
PRESETS = {
    "generic_webcam": {
        "width": 1280, "height": 720, "dfov_deg": 70.0,
        "notes": "Typical laptop webcam (65-80 deg diagonal). Calibrate for accuracy.",
    },
    "logitech_c920": {
        "width": 1920, "height": 1080, "dfov_deg": 78.0,
        "notes": "Logitech spec: 78 deg diagonal.",
    },
    "grove_vai_v2_ov5647_62": {
        # Seeed sells this as "OV5647-62 FOV" (product page also says 69.1).
        # OV5647 active area 3.674 x 2.738 mm (1.4 um pixels, 2592x1944).
        # Treated here as 62 deg diagonal on the 4:3 sensor; verify by calibrating.
        "width": 640, "height": 480, "dfov_deg": 62.0, "resize_mode": "crop",
        "notes": "Grove Vision AI V2 kit camera. Model input is usually a square "
                 "centre crop (e.g. 192x192 or 240x240) - pass width/height to get it.",
    },
    "grove_vai_v2_ov5647_160": {
        "width": 640, "height": 480, "dfov_deg": 160.0, "resize_mode": "crop",
        "notes": "Fisheye. Pinhole model is a poor fit; calibrate with distortion.",
    },
}
