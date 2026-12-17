"""sensor_msgs/Image <-> numpy without cv_bridge (one less dependency to install)."""

from __future__ import annotations

import numpy as np
from sensor_msgs.msg import Image

_CH = {"bgr8": 3, "rgb8": 3, "mono8": 1, "bgra8": 4, "rgba8": 4, "yuv422_yuy2": 2, "yuyv": 2}


def to_bgr(msg: Image):
    """Return an HxWx3 uint8 BGR array, or raise ValueError for unsupported encodings."""
    import cv2
    enc = msg.encoding.lower()
    if enc not in _CH:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    ch = _CH[enc]
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    rows = buf.reshape(msg.height, msg.step)[:, : msg.width * ch]
    img = rows.reshape(msg.height, msg.width, ch) if ch > 1 else rows.reshape(msg.height, msg.width)
    if enc == "bgr8":
        return img
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == "mono8":
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUY2)


def from_bgr(img, header=None) -> Image:
    msg = Image()
    if header is not None:
        msg.header = header
    msg.height, msg.width = img.shape[:2]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(img).tobytes()
    return msg
