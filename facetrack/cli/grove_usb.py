"""Use a Grove Vision AI V2 plugged into the laptop over USB.

The model runs on the module; this script reads its results (SSCMA AT
protocol) and runs the exact same facetrack core you'll run on the ESP32.
Good for testing the embedded detector + geometry before it goes on the drone.

    python -m facetrack.cli.grove_usb --port /dev/ttyACM0 --model face
    python -m facetrack.cli.grove_usb --port COM5 --model person --image --save-frames frames/

--model sets how target ids are interpreted:
    face    single-class face detector  (all boxes are faces)
    person  person detector             (all boxes are persons; face position is guessed)
    pose    YOLOv8-pose style keypoints (eyes/nose/ears used for face + IPD distance)
    coco    80-class COCO detector       (class 0 = person, others ignored)
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
import time

from ..camera import CameraModel
from ..control import AimController
from ..pipeline import FaceTrackPipeline
from ..sscma import SSCMASerial, parse_invoke
from .common import (Outputs, add_camera_args, add_output_args, current_pose, make_flight_link, add_pipeline_args, camera_from_args,
                     control_config_from_args, pipeline_config_from_args, result_json, run_controller)

LABELS = {
    "face": ({}, "face"),
    "person": ({}, "person"),
    "pose": ({0: "person"}, "person"),
    "coco": ({0: "person"}, "ignore"),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--model", default="face", choices=sorted(LABELS))
    ap.add_argument("--model-size", default="240x240",
                    help="WxH of the image the model's coordinates refer to (if the module doesn't report it)")
    ap.add_argument("--image", action="store_true", help="also stream JPEG previews (slower) and show a window")
    ap.add_argument("--save-frames", help="directory to save preview JPEGs (for calibrate --images)")
    add_camera_args(ap)
    add_pipeline_args(ap)
    add_output_args(ap)
    ap.set_defaults(preset="grove_vai_v2_ov5647_62")
    a = ap.parse_args(argv)

    mw, mh = (int(v) for v in a.model_size.lower().split("x"))
    cam: CameraModel = camera_from_args(a, mw, mh)
    pipe = FaceTrackPipeline(cam, pipeline_config_from_args(a))
    ctl = AimController(control_config_from_args(a))
    labels, default = LABELS[a.model]
    if a.save_frames:
        os.makedirs(a.save_frames, exist_ok=True)
    cv2 = np = None
    if a.image:
        import cv2  # noqa: F811
        import numpy as np  # noqa: F811
        from ..draw import draw

    dev = SSCMASerial(a.port, a.baud)
    dev.stop()
    time.sleep(0.2)
    dev.start(with_image=a.image or bool(a.save_frames))
    print(f"[facetrack] Grove model coords {mw}x{mh}, HFOV {cam.hfov_deg:.1f}°", file=sys.stderr)
    t0, n = time.time(), 0
    a.json = True  # this tool always prints JSON
    outs = Outputs(a)
    link = make_flight_link(a)
    try:
        while True:
            for ev in dev.read_events():
                if ev.get("name") != "INVOKE" or ev.get("type") != 1:
                    continue
                dets, res_wh = parse_invoke(ev, labels, default)
                img_b64 = ev.get("data", {}).get("image")
                frame = None
                if img_b64 and (a.image or a.save_frames):
                    raw = base64.b64decode(img_b64)
                    if a.save_frames:
                        with open(os.path.join(a.save_frames, f"f{n:05d}.jpg"), "wb") as fh:
                            fh.write(raw)
                    if cv2 is not None:
                        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                        if res_wh is None and frame is not None:
                            res_wh = (frame.shape[1], frame.shape[0])
                if res_wh and res_wh != (pipe.camera.width, pipe.camera.height):
                    pipe.set_camera(camera_from_args(a, *res_wh))
                now = time.time() - t0
                pose, rng = current_pose(a, pipe.cfg, link)
                if frame is not None and pipe.cfg.mode == "follow":
                    from ..appearance import add_signatures
                    add_signatures(frame, dets)   # with --image: recognise the followed person by clothes
                res = pipe.process(dets, now, pose, rng)
                cmd = run_controller(ctl, res, now, link)
                outs.emit(res, cmd, pose)
                if frame is not None:
                    cv2.imshow("grove", cv2.resize(draw(frame, res, pipe.camera, cmd), None, fx=2, fy=2))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return 0
                n += 1
    except KeyboardInterrupt:
        pass
    finally:
        dev.stop()
        outs.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
