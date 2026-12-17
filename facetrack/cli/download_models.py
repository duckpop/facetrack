"""Download the YuNet face model (~230 kB) and the hand gesture model (~8 MB) to ~/.cache/facetrack/."""

from __future__ import annotations

import os
import sys
import urllib.request

from ..detectors.opencv_detectors import DEFAULT_MODEL_DIR, YUNET_FILE, YUNET_URL
from ..hands import GESTURE_FILE, GESTURE_URL

MODELS = [
    (YUNET_FILE, YUNET_URL, "YuNet face detector"),
    (GESTURE_FILE, GESTURE_URL, "MediaPipe gesture recognizer (hand gestures)"),
]


def main() -> int:
    os.makedirs(DEFAULT_MODEL_DIR, exist_ok=True)
    rc = 0
    for name, url, what in MODELS:
        dst = os.path.join(DEFAULT_MODEL_DIR, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 10000:
            print(f"{what}: already there ({dst})")
            continue
        print(f"{what}: downloading {url}\n -> {dst}")
        try:
            urllib.request.urlretrieve(url, dst)
        except OSError as e:
            print(f"  failed: {e}", file=sys.stderr)
            rc = 1
            continue
        size = os.path.getsize(dst)
        if size < 10000:
            print(f"  download looks wrong ({size} bytes; probably a Git LFS pointer). "
                  "Download the file manually.", file=sys.stderr)
            rc = 1
        else:
            print(f"  ok ({size} bytes)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
