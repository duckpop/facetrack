"""Checkerboard calibration -> camera JSON usable with --calib (laptop or Grove).

Print a checkerboard (default 9x6 inner corners, e.g. OpenCV's pattern.png),
measure one square, then either:

    python -m facetrack.cli.calibrate --source 0 --square-mm 24 -o laptop_cam.json
        (live: press SPACE to grab ~15 views at different angles/positions, C to compute)

    python -m facetrack.cli.calibrate --images "frames/*.jpg" --square-mm 24 -o grove_cam.json
        (offline, e.g. frames saved by facetrack.cli.grove_usb --save-frames)

Calibrate at the exact resolution / crop the detector will see.
"""

from __future__ import annotations

import argparse
import glob
import sys

import cv2
import numpy as np

from ..camera import CameraModel


def calibrate(images, cols, rows, square_mm):
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (square_mm / 1000.0)
    obj, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for im in images:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), crit)
            obj.append(objp)
            img_pts.append(corners)
    if len(obj) < 5:
        raise RuntimeError(f"only {len(obj)} usable views, need at least 5 (10-20 recommended)")
    rms, k, dist, _, _ = cv2.calibrateCamera(obj, img_pts, size, None, None)
    cam = CameraModel(size[0], size[1], float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]),
                      tuple(float(v) for v in dist.ravel()[:5]), "checkerboard")
    return cam, rms, len(obj)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None, help="camera index for live capture")
    ap.add_argument("--images", help="glob of images for offline calibration")
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("-o", "--out", default="camera.json")
    a = ap.parse_args(argv)

    images = []
    if a.images:
        images = [cv2.imread(p) for p in sorted(glob.glob(a.images))]
        images = [i for i in images if i is not None]
    else:
        cap = cv2.VideoCapture(int(a.source or 0))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            vis = f.copy()
            found, corners = cv2.findChessboardCorners(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (a.cols, a.rows),
                                                       flags=cv2.CALIB_CB_FAST_CHECK)
            if found:
                cv2.drawChessboardCorners(vis, (a.cols, a.rows), corners, found)
            cv2.putText(vis, f"views: {len(images)}  SPACE grab, C compute, Q quit", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("calibrate", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" ") and found:
                images.append(f)
            elif k == ord("c"):
                break
            elif k == ord("q"):
                return 1
        cap.release()
        cv2.destroyAllWindows()
    cam, rms, n = calibrate(images, a.cols, a.rows, a.square_mm)
    cam.save_json(a.out)
    print(f"saved {a.out}: {cam.width}x{cam.height} fx={cam.fx:.1f} fy={cam.fy:.1f} "
          f"HFOV {cam.hfov_deg:.1f}° from {n} views, reprojection RMS {rms:.3f}px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
