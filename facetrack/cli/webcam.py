"""Laptop test app: webcam (or video/image) -> boxes, distances, aim angles.

    python -m facetrack.cli.webcam                      # default webcam, generic FOV
    python -m facetrack.cli.webcam --dfov 78 --persons  # your lens's FOV + body detector
    python -m facetrack.cli.webcam --calib cam.json --json
    python -m facetrack.cli.webcam --csv run1.csv --udp 127.0.0.1:5005   # log + stream to another program
    python -m facetrack.cli.webcam --source 0 --right-source 1 --stereo stereo.json   # two cameras: real distance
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

from ..camera import CameraModel
from ..capture import is_image, open_pair, open_source
from ..control import AimController
from ..detectors import make_detector
from ..draw import MODE_KEYS, draw, draw_mode_bar
from ..faceid import FaceId
from ..hands import GestureEngine, try_make_hands
from ..pipeline import FaceTrackPipeline, next_mode
from .common import (Outputs, add_camera_args, add_output_args, add_pipeline_args, camera_from_args,
                     control_config_from_args, current_pose, log, make_flight_link,
                     pipeline_config_from_args, run_controller)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0",
                    help="camera index, video file, stream URL, image file, or picam0 / picam1 (Raspberry Pi camera modules)")
    ap.add_argument("--right-source", help="the right-hand camera of a pair (--source is the left one, seen from "
                                           "behind the cameras); needs --stereo")
    ap.add_argument("--stereo", help="two-camera calibration file from facetrack-calibrate --right-source; "
                                     "replaces the camera specs below")
    ap.add_argument("--width", type=int, default=1280, help="requested capture width")
    ap.add_argument("--height", type=int, default=720, help="requested capture height")
    ap.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar"])
    ap.add_argument("--yunet-model", help="path to face_detection_yunet_2023mar.onnx")
    ap.add_argument("--persons", action="store_true", help="also run the HOG person detector (body-height distance)")
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--known-distance", type=float, help="metres, for the K self-calibration key")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--gestures", nargs="?", choices=["on", "off"], const="off", default="on",
                    help="turn the hand signs off: --gestures, or --gestures off.  They are on by default (needs "
                         "mediapipe), held for a moment: fist = tripod mode (group mode with several people), "
                         "thumbs up = follow me, two fingers = start/stop a video, open palm = photo; in tripod "
                         "mode a pointing fingertip joins the person in the shot. follow mode: only the fist")
    ap.add_argument("--photo-dir", default="~/facetrack_photos", help="where photos and videos are saved")
    ap.add_argument("--save", help="write the annotated frame(s) here (image path, or video .mp4/.avi)")
    add_camera_args(ap)
    add_pipeline_args(ap)
    add_output_args(ap)
    a = ap.parse_args(argv)

    if bool(a.stereo) != bool(a.right_source):
        ap.error("two cameras need both --right-source and --stereo (from facetrack-calibrate --right-source)")
    still = is_image(a.source)
    cap = right = depth = None
    if still:
        frame = cv2.imread(a.source)
        if a.stereo:
            right = cv2.imread(a.right_source)
        if frame is None or (a.stereo and right is None):
            print(f"cannot read {a.source if frame is None else a.right_source}", file=sys.stderr)
            return 1
    else:
        cap = (open_pair(a.source, a.right_source, a.width, a.height, log) if a.stereo
               else open_source(a.source, a.width, a.height))
        if not cap.isOpened():
            print(f"cannot open {a.source}" + (f" and {a.right_source}" if a.stereo else ""), file=sys.stderr)
            return 1
        ok, frame = cap.read()
        if not ok:
            print("camera returned no frames", file=sys.stderr)
            return 1
        if a.stereo:
            frame, right = frame
    h, w = frame.shape[:2]  # what the camera actually gives, not what we asked for

    if a.stereo:
        from ..stereo import StereoDepth, StereoRig
        depth = StereoDepth(StereoRig.load(a.stereo).scaled(w, h), log)
        cam = depth.rig.left
        log(f"two cameras, {depth.rig.baseline_m * 100:.1f} cm apart")
    else:
        cam = camera_from_args(a, w, h)
    log(f"camera {cam.name or '?'}: {w}x{h}, fx={cam.fx:.1f} fy={cam.fy:.1f}, "
        f"HFOV {cam.hfov_deg:.1f}°, VFOV {cam.vfov_deg:.1f}°")
    detect = make_detector(a.detector, a.persons, a.yunet_model)
    pipe = FaceTrackPipeline(cam, pipeline_config_from_args(a))
    # face box height differs per detector
    pipe.cfg.distance.face_height_m = pipe.cfg.distance.face_width_m * detect.face_box_aspect
    if still:
        pipe.cfg.tracker.min_hits = 1
    ctl = AimController(control_config_from_args(a))
    face_id = FaceId(log)
    gest = None
    if a.gestures == "on":
        hands = try_make_hands(log=log)
        if hands is not None:
            gest = GestureEngine(hands, a.photo_dir, log)
            log("hand signs on (--gestures off turns them off)")

    n, t0, writer = 0, time.time(), None
    switched_at = 0.0
    outs = Outputs(a)
    link = make_flight_link(a)
    while True:
        now = time.time() - t0
        pose, rng = current_pose(pipe.cfg, link)
        dets = detect(frame)
        mode = pipe.cfg.mode
        face_sig = face_id.on(frame, dets) if mode == "follow" else None
        gres = None
        if gest is not None:
            gres = gest.step(frame, now, pipe)
            if pipe.cfg.mode != mode:
                switched_at = time.time()
        res = pipe.process(dets, now, pose, rng, gres.finger_px if gres else None, face_sig,
                           depth.on(frame, right) if depth else None)
        cmd = run_controller(ctl, res, now, link)
        outs.emit(res, cmd, pose, gres)
        if a.save or not a.headless:
            draw(frame, res, pipe.camera, cmd)
            if gest is not None:
                gest.overlay(frame, gres, now)
            draw_mode_bar(frame, pipe.cfg.mode, time.time() - switched_at,
                          "HAND SIGNS OFF" if a.gestures == "on" and gest is None else "")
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
            key = cv2.waitKey(0 if still else 1) & 0xFF
            if key == ord("q") or key == 27:
                break
            new_mode = MODE_KEYS.get(key)
            if key == ord("g"):
                new_mode = next_mode(pipe.cfg.mode)
            if new_mode and new_mode != pipe.cfg.mode:
                pipe.set_mode(new_mode)
                switched_at = time.time()
                log(f"mode: {new_mode}")
            if key == ord("r"):
                pipe.reset_lock()
                log("lock cleared: following the next person seen")
            if key == ord("s"):
                pipe.camera.save_json("camera.json")
                log("saved camera.json")
            if key == ord("k") and depth:
                log("K is not needed with --stereo")
            elif key == ord("k"):
                faces = [f for f in res.faces if not f.derived_from_person]
                if not a.known_distance or not faces:
                    log("K needs --known-distance and a visible face")
                else:
                    f = max(faces, key=lambda f: f.bbox.area)
                    pipe.camera = cam = CameraModel.from_known_face(w, h, f.bbox.w, a.known_distance,
                                                                    pipe.cfg.distance.face_width_m)
                    log(f"self-calibrated: fx=fy={cam.fx:.1f}px, HFOV {cam.hfov_deg:.1f}° (press S to save)")
        n += 1
        if still or (a.max_frames and n >= a.max_frames):
            break
        ok, frame = cap.read()
        if not ok:
            break
        if a.stereo:
            frame, right = frame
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
