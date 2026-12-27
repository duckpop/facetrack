"""Checkerboard calibration -> camera JSON usable with --calib (laptop or Grove).

Print a checkerboard (default 9x6 inner corners, e.g. OpenCV's pattern.png),
measure one square, then either:

    python -m facetrack.cli.calibrate --source 0 --square-mm 24 -o laptop_cam.json
        (live: press SPACE to grab ~15 views at different angles/positions, C to compute)

    python -m facetrack.cli.calibrate --images "frames/*.jpg" --square-mm 24 -o grove_cam.json
        (offline, e.g. frames saved by facetrack.cli.grove_usb --save-frames)

Two cameras (real distance, see docs/STEREO.md): fix both on one stiff bar first, then

    python -m facetrack.cli.calibrate --source 0 --right-source 1 --square-mm 24 -o stereo.json
    python -m facetrack.cli.calibrate --images "left/*.jpg" --right-images "right/*.jpg" --square-mm 24 -o stereo.json

Calibrate at the exact resolution / crop the detector will see.
"""

from __future__ import annotations

import argparse
import glob
import sys

import cv2
import numpy as np

from ..camera import CameraModel
from ..capture import open_pair, open_source


CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def _board(cols, rows, square_mm):
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (square_mm / 1000.0)
    return objp


def _corners(im, cols, rows):
    """The board's corners in one picture, or None."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), CRIT) if ok else None


def _enough(n):
    if n < 5:
        raise RuntimeError(f"only {n} usable views, need at least 5 (10-20 recommended)")


def calibrate(images, cols, rows, square_mm):
    img_pts = [c for c in (_corners(im, cols, rows) for im in images) if c is not None]
    _enough(len(img_pts))
    return _calibrate_points(img_pts, images[0].shape[1::-1], _board(cols, rows, square_mm))


def calibrate_pair(pairs, cols, rows, square_mm):
    """pairs: (left, right) pictures taken at the same moment."""
    from ..stereo import StereoRig
    pts = [(_corners(l, cols, rows), _corners(r, cols, rows)) for l, r in pairs]
    pts = [p for p in pts if p[0] is not None and p[1] is not None]
    _enough(len(pts))
    left_pts, right_pts = zip(*pts)
    size, board = pairs[0][0].shape[1::-1], _board(cols, rows, square_mm)
    if pairs[0][1].shape[1::-1] != size:
        raise RuntimeError("both cameras must give pictures of the same size")
    left, right = (_calibrate_points(p, size, board)[0] for p in (left_pts, right_pts))
    k = [np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]]) for c in (left, right)]
    rms, *_, R, T, _, _ = cv2.stereoCalibrate([board] * len(pts), left_pts, right_pts, k[0], np.array(left.dist),
                                              k[1], np.array(right.dist), size, flags=cv2.CALIB_FIX_INTRINSIC,
                                              criteria=(CRIT[0], 100, 1e-6))
    return StereoRig(left, right, tuple(map(float, R.ravel())), tuple(map(float, T.ravel()))), rms, len(pts)


def _calibrate_points(img_pts, size, board):
    rms, k, dist, _, _ = cv2.calibrateCamera([board] * len(img_pts), img_pts, size, None, None)
    cam = CameraModel(size[0], size[1], float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]),
                      tuple(float(v) for v in dist.ravel()[:5]), "checkerboard")
    return cam, rms, len(img_pts)


def _read(pattern):
    images = [cv2.imread(p) for p in sorted(glob.glob(pattern))]
    return [i for i in images if i is not None]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None, help="camera index, or picam0 / picam1, for live capture")
    ap.add_argument("--right-source", help="the right-hand camera of a pair (seen from behind the cameras)")
    ap.add_argument("--images", help="glob of images for offline calibration")
    ap.add_argument("--right-images", help="the right camera's images, same order as --images")
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("-o", "--out", help="default: camera.json, or stereo.json for two cameras")
    a = ap.parse_args(argv)
    if a.right_images and not a.images:
        ap.error("--right-images needs --images")
    two = bool(a.right_images if a.images else a.right_source)
    out = a.out or ("stereo.json" if two else "camera.json")

    images = []
    if a.images:
        images = _read(a.images)
        if two:
            rights = _read(a.right_images)
            if len(rights) != len(images):
                print(f"{len(images)} left but {len(rights)} right images: they must be pairs", file=sys.stderr)
                return 1
            images = list(zip(images, rights))
    else:
        src = a.source or "0"
        cap = (open_pair(src, a.right_source, a.width, a.height) if two else open_source(src, a.width, a.height))
        if not cap.isOpened():
            print("cannot open the camera" + ("s" if two else ""), file=sys.stderr)
            return 1
        while True:
            ok, f = cap.read()
            if not ok:
                break
            views, found = [], True
            for im in (f if two else (f,)):
                vis = im.copy()
                ok, corners = cv2.findChessboardCorners(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (a.cols, a.rows),
                                                        flags=cv2.CALIB_CB_FAST_CHECK)
                if ok:
                    cv2.drawChessboardCorners(vis, (a.cols, a.rows), corners, ok)
                found = found and ok
                views.append(vis)
            vis = np.hstack(views)
            if two:
                vis = cv2.resize(vis, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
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
    if two:
        rig, rms, n = calibrate_pair(images, a.cols, a.rows, a.square_mm)
        rig.save(out)
        print(f"saved {out}: from {n} views, reprojection RMS {rms:.3f}px"
              + ("" if rms < 0.4 else " (high: distances will be off. Hold the board flat and still, and try again)"))
        print(f"The cameras are {rig.baseline_m * 100:.1f} cm apart. Check that with a ruler, lens to lens: "
              "if it is wrong, --square-mm or the calibration is wrong.")
        return 0
    cam, rms, n = calibrate(images, a.cols, a.rows, a.square_mm)
    cam.save_json(out)
    print(f"saved {out}: {cam.width}x{cam.height} fx={cam.fx:.1f} fy={cam.fy:.1f} "
          f"HFOV {cam.hfov_deg:.1f}° from {n} views, reprojection RMS {rms:.3f}px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
