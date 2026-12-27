"""Opening cameras: one, or two that are read together (webcams, files, Raspberry Pi camera modules)."""

from __future__ import annotations

import sys

import cv2

IMAGES = (".jpg", ".jpeg", ".png", ".bmp")
FPS = 30.0
STEREO_FOCUS_M = 4.0     # two cameras: focus is locked here, because refocusing would undo the calibration
MAX_SKEW_MS = 5.0


def is_image(source: str) -> bool:
    return source.lower().endswith(IMAGES)


class PiCamera:
    """Raspberry Pi camera module via picamera2 (apt install python3-picamera2), with the
    VideoCapture methods this program uses.  sync: "Server" or "Client" for one of two cameras."""

    def __init__(self, width: int, height: int, index: int = 0, sync: str = ""):
        from picamera2 import Picamera2
        self.cam = Picamera2(index)
        # "RGB888" in picamera2 is stored B, G, R: exactly what OpenCV expects
        self.cam.configure(self.cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"}))
        if sync:
            from libcamera import controls
            wanted = {"FrameRate": FPS}
            if "LensPosition" in self.cam.camera_controls:
                wanted.update(AfMode=controls.AfModeEnum.Manual, LensPosition=1.0 / STEREO_FOCUS_M)
            self.cam.set_controls(wanted)
            try:      # start both exposures at the same moment (needs a recent Raspberry Pi OS)
                self.cam.set_controls({"SyncMode": getattr(controls.rpi.SyncModeEnum, sync)})
            except (AttributeError, RuntimeError) as e:
                print(f"[facetrack] this system can't synchronise the Pi cameras ({e})", file=sys.stderr)
        self.cam.start()
        self._img, self._ms = None, 0.0

    def isOpened(self) -> bool:
        return True

    def set(self, *args) -> bool:
        return False

    def get(self, prop) -> float:
        return {cv2.CAP_PROP_POS_MSEC: self._ms, cv2.CAP_PROP_FPS: FPS}.get(prop, 0.0)

    def grab(self) -> bool:
        req = self.cam.capture_request()
        self._img, self._ms = req.make_array("main"), req.get_metadata().get("SensorTimestamp", 0) / 1e6
        req.release()
        return True

    def retrieve(self):
        return True, self._img

    def read(self):
        self.grab()
        return self.retrieve()

    def release(self) -> None:
        self.cam.stop()


class StereoCamera:
    """Two opened cameras read as one: read() gives (ok, (left, right)).

    Ordinary webcams don't take their pictures at the same moment.  This pairs the pictures that
    are closest in time, using the driver's time stamps, and says so once if that isn't close enough."""

    def __init__(self, left, right, log=print):
        self.caps, self.log = (left, right), log
        self.half_frame_ms = 600.0 / (left.get(cv2.CAP_PROP_FPS) or FPS)
        self._skews = []

    def isOpened(self) -> bool:
        return all(c.isOpened() for c in self.caps)

    def get(self, prop) -> float:
        return self.caps[0].get(prop)

    def set(self, prop, value) -> bool:
        return all([c.set(prop, value) for c in self.caps])

    def read(self):
        if not all([c.grab() for c in self.caps]):
            return False, None
        for _ in range(4):
            skew = self.caps[0].get(cv2.CAP_PROP_POS_MSEC) - self.caps[1].get(cv2.CAP_PROP_POS_MSEC)
            if abs(skew) <= self.half_frame_ms:
                break
            if not self.caps[0 if skew < 0 else 1].grab():   # the older picture: take the next one
                return False, None
        self._check(abs(skew))
        (ok1, left), (ok2, right) = (c.retrieve() for c in self.caps)
        return ok1 and ok2, (left, right)

    def _check(self, skew: float) -> None:
        if len(self._skews) < 60:
            self._skews.append(skew)
            typical = sorted(self._skews)[30] if len(self._skews) == 60 else 0.0
            if typical > MAX_SKEW_MS:
                self.log(f"the two cameras take their pictures {typical:.0f} ms apart: distances are less exact "
                         "while the person or the drone moves (see docs/STEREO.md)")

    def release(self) -> None:
        for c in self.caps:
            c.release()


def open_source(source: str, width: int, height: int, sync: str = ""):
    """source: camera index, file, URL, or picam / picam0 / picam1 (Raspberry Pi camera modules)."""
    if source in ("picam", "picam0", "picam1"):
        return PiCamera(width, height, int(source[5:] or 0), sync)
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if sync and source.isdigit():   # two uncompressed video streams don't fit on one USB bus
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def open_pair(left: str, right: str, width: int, height: int, log=print) -> StereoCamera:
    # the client starts first, so that it doesn't miss the server's first timing message
    r = open_source(right, width, height, "Client")
    return StereoCamera(open_source(left, width, height, "Server"), r, log)
