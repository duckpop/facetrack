"""Laptop test app: webcam (or video/image) -> boxes, distances, aim angles.

    python -m facetrack.cli.webcam                      # default webcam, generic FOV
    python -m facetrack.cli.webcam --dfov 78 --persons  # your lens's FOV + body detector
    python -m facetrack.cli.webcam --calib cam.json --json
    python -m facetrack.cli.webcam --csv run1.csv --udp 127.0.0.1:5005   # log + stream to another program
    python -m facetrack.cli.webcam --known-distance 1.0 # stand 1 m away, press K to self-calibrate

Modes (--mode, or press G):  follow | tripod | group   (see README "Flight modes")

Keys:  1 follow | 2 tripod | 3 group | g next mode | r follow: forget the person, lock onto the next one |
q quit | k calibrate focal length from your face at --known-distance | s save the camera model to camera.json
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from ..appearance import add_signatures
from ..camera import CameraModel
from ..control import AimController
from ..detectors import make_detector
from ..draw import MODE_KEYS, draw, draw_mode_bar
from ..faceid import FaceId
from ..hands import GestureEngine, try_make_hands
from ..pipeline import FaceTrackPipeline, next_mode
from .common import (Outputs, add_camera_args, add_output_args, add_pipeline_args, camera_from_args,
                     control_config_from_args, current_pose, make_flight_link, pipeline_config_from_args,
                     run_controller)


class PiCamera:
    """Raspberry Pi camera module via picamera2 (apt install python3-picamera2), with the
    two VideoCapture methods this app uses."""

    def __init__(self, width: int, height: int):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        # "RGB888" in picamera2 is stored B, G, R: exactly what OpenCV expects
        self.cam.configure(self.cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"}))
        self.cam.start()

    def isOpened(self) -> bool:
        return True

    def set(self, *args) -> bool:
        return False

    def read(self):
        return True, self.cam.capture_array()

    def release(self) -> None:
        self.cam.stop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0",
                    help="camera index, video file, stream URL, image file, or 'picam' (Raspberry Pi camera module)")
    ap.add_argument("--width", type=int, default=1280, help="requested capture width")
    ap.add_argument("--height", type=int, default=720, help="requested capture height")
    ap.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar"])
    ap.add_argument("--yunet-model", help="path to face_detection_yunet_2023mar.onnx")
    ap.add_argument("--persons", action="store_true", help="also run the HOG person detector (body-height distance)")
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--known-distance", type=float, help="metres, for the K self-calibration key")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--gestures", action="store_true",
                    help="hand gestures (needs mediapipe), held for a moment: fist = stop, thumbs up = follow me, "
                         "two fingers = start/stop a video, open palm = photo; in tripod mode a pointing fingertip "
                         "joins the person in the shot. follow mode: only the fist, until stopped")
    ap.add_argument("--photo-dir", default="~/facetrack_photos", help="where photos and videos are saved")
    ap.add_argument("--save", help="write the annotated frame(s) here (image path, or video .mp4/.avi)")
    add_camera_args(ap)
    add_pipeline_args(ap)
    add_output_args(ap)
    a = ap.parse_args(argv)

    is_image = a.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    cap = None
    if is_image:
        frame = cv2.imread(a.source)
        if frame is None:
            print(f"cannot read {a.source}", file=sys.stderr)
            return 1
    else:
        src = int(a.source) if a.source.isdigit() else a.source
        cap = PiCamera(a.width, a.height) if a.source == "picam" else cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"cannot open {a.source}", file=sys.stderr)
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        ok, frame = cap.read()
        if not ok:
            print("camera returned no frames", file=sys.stderr)
            return 1
    h, w = frame.shape[:2]  # what the camera actually gives, not what we asked for

    cam = camera_from_args(a, w, h)
    print(f"[facetrack] camera {cam.name or '?'}: {w}x{h}, fx={cam.fx:.1f} fy={cam.fy:.1f}, "
          f"HFOV {cam.hfov_deg:.1f}°, VFOV {cam.vfov_deg:.1f}°", file=sys.stderr)
    detect = make_detector(a.detector, a.persons, a.yunet_model)
    pipe = FaceTrackPipeline(cam, pipeline_config_from_args(a))
    # face box height differs per detector
    pipe.cfg.distance.face_height_m = pipe.cfg.distance.face_width_m * detect.face_box_aspect
    if is_image:
        pipe.cfg.tracker.min_hits = 1
    ctl = AimController(control_config_from_args(a))
    face_id = FaceId(log=lambda m: print(f"[facetrack] {m}", file=sys.stderr))
    gest = None
    if a.gestures:
        hands = try_make_hands(log=lambda m: print(f"[facetrack] {m}", file=sys.stderr))
        if hands is not None:
            gest = GestureEngine(hands, a.photo_dir)

    n, t0, writer = 0, time.time(), None
    switched_at = 0.0
    outs = Outputs(a)
    link = make_flight_link(a)
    while True:
        now = time.time() - t0
        pose, rng = current_pose(pipe.cfg, link)
        dets = detect(frame)
        face_sig = None
        if pipe.cfg.mode == "follow":     # recognise the person again after a loss
            add_signatures(frame, dets)   # by clothes colours
            face_sig = face_id.on(frame)  # by face
        gres = photo = None
        if gest is not None:
            gres, photo = gest.step(frame, now, pipe.gestures_allowed(), pipe.hand_owners())
            msg = pipe.on_gesture(gres.fired, gres.fired_px)
            if msg:
                ctl.reset()
                print(f"[facetrack] {msg}", file=sys.stderr)
                if gres.fired == "go":
                    switched_at = time.time()
            if gres.fired == "video":
                print(f"[facetrack] video {'started: ' + gres.video if gres.video else 'stopped'}", file=sys.stderr)
            if photo:
                print(f"[facetrack] photo saved: {photo}", file=sys.stderr)
        res = pipe.process(dets, now, pose, rng, gres.finger_px if gres else None, face_sig)
        cmd = run_controller(ctl, res, now, link)
        outs.emit(res, cmd, pose, gres, photo)
        if a.save or not a.headless:
            draw(frame, res, pipe.camera, cmd)
            if gest is not None:
                gest.overlay(frame, gres, now)
            draw_mode_bar(frame, pipe.cfg.mode, time.time() - switched_at)
            if a.save:
                if a.save.lower().endswith((".mp4", ".avi")):
                    if writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*("mp4v" if a.save.lower().endswith(".mp4") else "MJPG"))
                        writer = cv2.VideoWriter(a.save, fourcc, 30, (w, h))
                    writer.write(frame)
                else:
                    cv2.imwrite(a.save, frame)
        if not a.headless:
            cv2.imshow("facetrack", frame)
            key = cv2.waitKey(0 if is_image else 1) & 0xFF
            if key == ord("q") or key == 27:
                break
            new_mode = MODE_KEYS.get(key)
            if key == ord("g"):
                new_mode = next_mode(pipe.cfg.mode)
            if new_mode and (new_mode != pipe.cfg.mode or pipe.stopped):
                pipe.set_mode(new_mode)
                ctl.reset()
                switched_at = time.time()
                print(f"[facetrack] mode: {pipe.cfg.mode}", file=sys.stderr)
            if key == ord("r"):
                pipe.reset_lock()
                print("[facetrack] lock cleared: following the next person seen", file=sys.stderr)
            if key == ord("s"):
                cam.save_json("camera.json")
                print("[facetrack] saved camera.json", file=sys.stderr)
            if key == ord("k"):
                faces = [f for f in res.faces if not f.derived_from_person]
                if not a.known_distance or not faces:
                    print("[facetrack] K needs --known-distance and a visible face", file=sys.stderr)
                else:
                    f = max(faces, key=lambda f: f.bbox.area)
                    cam = CameraModel.from_known_face(w, h, f.bbox.w, a.known_distance,
                                                      pipe.cfg.distance.face_width_m)
                    pipe.set_camera(cam)
                    print(f"[facetrack] self-calibrated: fx=fy={cam.fx:.1f}px, HFOV {cam.hfov_deg:.1f}°"
                          " (press S to save)", file=sys.stderr)
        n += 1
        if is_image or (a.max_frames and n >= a.max_frames):
            break
        ok, frame = cap.read()
        if not ok:
            break
    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
    outs.close()
    if not a.headless:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
