"""Distance + direction from a Grove Vision AI V2 in a few lines (needs pyserial).

Plug the Grove into a Raspberry Pi (or laptop) by USB.  The face model runs on the
Grove; this turns its boxes into distance and aim angles with the facetrack core.

    from facetrack.grove import GroveDistance
    for r in GroveDistance("/dev/ttyACM0"):
        if r.found:
            print(r.distance_m, r.yaw_deg, r.pitch_deg)

Each reading is a ``Reading``:
    found        a person/face is being tracked
    distance_m   best distance estimate (method 1 + method 2 if a pose is given)
    size_m       method 1 (face/body size);  ground_m: method 2 (ground plane) or None
    yaw_deg      + = target is to the right;  pitch_deg: + = target is above centre
    n_faces      faces in view;  result: the full FrameResult if you want everything
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, Optional

from .camera import CameraModel
from .geometry import CameraPose
from .pipeline import FaceTrackPipeline, PipelineConfig
from .sscma import SSCMASerial, parse_invoke
from .types import FrameResult

LABELS = {
    "face": ({}, "face"),
    "person": ({}, "person"),
    "pose": ({0: "person"}, "person"),
    "coco": ({0: "person"}, "ignore"),
}


@dataclass
class Reading:
    t: float
    found: bool
    distance_m: Optional[float]
    size_m: Optional[float]
    ground_m: Optional[float]
    yaw_deg: Optional[float]
    pitch_deg: Optional[float]
    n_faces: int
    result: FrameResult


class GroveDistance:
    """Iterate over readings from a Grove Vision AI V2 on USB serial.

    model: what the Grove runs: face | person | pose | coco (flash it with SenseCraft AI).
    model_size: (w, h) of the model input, used until the module reports it.
    camera: a CameraModel for the model-input image; default: the kit OV5647 62 deg lens.
    mode: tripod (one person, default) or group (box around everyone).
    pose: optional CameraPose(height_m, tilt_down_deg) to enable method 2.
    """

    def __init__(self, port: str = "/dev/ttyACM0", model: str = "face", model_size=(240, 240),
                 camera: Optional[CameraModel] = None, mode: str = "tripod",
                 pose: Optional[CameraPose] = None, baud: int = 921600):
        self.labels, self.default = LABELS[model]
        self.camera = camera or CameraModel.from_preset("grove_vai_v2_ov5647_62", *model_size)
        self._fixed_camera = camera is not None
        self.pipe = FaceTrackPipeline(self.camera, PipelineConfig(mode=mode, default_pose=pose))
        self.dev = SSCMASerial(port, baud)
        self.t0 = time.time()

    def set_pose(self, pose: Optional[CameraPose]) -> None:
        """Update camera height/tilt (e.g. from your flight controller) for method 2."""
        self.pipe.cfg.default_pose = pose

    def __iter__(self) -> Iterator[Reading]:
        self.dev.stop()
        time.sleep(0.2)
        self.dev.start(with_image=False)
        try:
            while True:
                for ev in self.dev.read_events():
                    if ev.get("name") != "INVOKE" or ev.get("type") != 1:
                        continue
                    yield self.process_event(ev)
        finally:
            self.dev.stop()

    def process_event(self, ev: dict) -> Reading:
        dets, wh = parse_invoke(ev, self.labels, self.default)
        if wh and not self._fixed_camera and wh != (self.pipe.camera.width, self.pipe.camera.height):
            self.pipe.set_camera(CameraModel.from_preset("grove_vai_v2_ov5647_62", *wh))
        res = self.pipe.process(dets, time.time() - self.t0)
        t = res.target
        return Reading(res.timestamp, t is not None, res.target_distance_m, res.target_distance_size_m,
                       res.target_distance_ground_m, t.yaw_deg if t else None, t.pitch_deg if t else None,
                       len(res.faces), res)

    def close(self) -> None:
        self.dev.stop()
