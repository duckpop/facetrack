"""sensor_msgs/Image <-> numpy without cv_bridge (one less dependency to install)."""

from __future__ import annotations

import cv2
import numpy as np
from sensor_msgs.msg import Image

# encoding -> (channels, conversion to BGR)
_ENCODINGS = {
    "bgr8": (3, None), "rgb8": (3, cv2.COLOR_RGB2BGR), "mono8": (1, cv2.COLOR_GRAY2BGR),
    "bgra8": (4, cv2.COLOR_BGRA2BGR), "rgba8": (4, cv2.COLOR_RGBA2BGR),
    "yuv422_yuy2": (2, cv2.COLOR_YUV2BGR_YUY2), "yuyv": (2, cv2.COLOR_YUV2BGR_YUY2),
}


def to_bgr(msg: Image):
    """Return an HxWx3 uint8 BGR array, or raise ValueError for unsupported encodings."""
    enc = msg.encoding.lower()
    if enc not in _ENCODINGS:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    ch, conversion = _ENCODINGS[enc]
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    rows = buf.reshape(msg.height, msg.step)[:, : msg.width * ch]
    img = rows.reshape(msg.height, msg.width, ch)
    return img if conversion is None else cv2.cvtColor(img, conversion)


def from_bgr(img, header) -> Image:
    msg = Image()
    msg.header = header
    msg.height, msg.width = img.shape[:2]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = img.tobytes()
    return msg
