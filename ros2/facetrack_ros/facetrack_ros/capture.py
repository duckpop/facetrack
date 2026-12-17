"""Open a webcam robustly.

Webcams differ in which formats/resolutions they accept, and OpenCV may pick
the GStreamer backend, which can fail with "Internal data stream error" after
property changes.  So try a few configurations, most capable first, and keep
the first one that actually delivers frames.
"""

from __future__ import annotations

import time

import cv2


def _attempts(dev: str, width: int, height: int, fps: float):
    is_file = not dev.isdigit() and not dev.startswith("/dev/")
    src = int(dev) if dev.isdigit() else dev
    if is_file:
        yield "file", src, cv2.CAP_ANY, {}
        return
    size = {cv2.CAP_PROP_FRAME_WIDTH: width, cv2.CAP_PROP_FRAME_HEIGHT: height}
    mjpg = {cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG")}  # must be set before the size
    yield "V4L2, MJPG, requested size", src, cv2.CAP_V4L2, {**mjpg, **size, cv2.CAP_PROP_FPS: fps}
    yield "V4L2, requested size", src, cv2.CAP_V4L2, size
    yield "V4L2, camera default format", src, cv2.CAP_V4L2, {}
    yield "default backend, requested size", src, cv2.CAP_ANY, size
    yield "default backend, camera default format", src, cv2.CAP_ANY, {}


def open_camera(dev: str, width: int, height: int, fps: float, log=print, tries: int = 15):
    """Return (cap, first_frame, description).  Raises RuntimeError if nothing works."""
    dev = str(dev)
    errors = []
    for desc, src, backend, props in _attempts(dev, width, height, fps):
        cap = cv2.VideoCapture(src, backend)
        if not cap.isOpened():
            errors.append(f"{desc}: cannot open")
            cap.release()
            continue
        for prop, val in props.items():   # dict order: FOURCC first, then size, then fps
            cap.set(prop, val)
        if backend == cv2.CAP_V4L2:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame = None
        for _ in range(tries):             # some cameras need a few reads to warm up
            ok, f = cap.read()
            if ok and f is not None and f.size:
                frame = f
                break
            time.sleep(0.1)
        if frame is not None:
            return cap, frame, desc
        errors.append(f"{desc}: no frames")
        cap.release()
        log(f"camera {dev}: '{desc}' gave no frames, trying the next option")
    raise RuntimeError(f"camera {dev} returned no frames ({'; '.join(errors)}). "
                       "Is another app using it? Try device:=1 or check `v4l2-ctl --list-devices`.")
