"""Download the YuNet face model (~230 kB) to ~/.cache/facetrack/."""

from __future__ import annotations

import os
import sys
import urllib.request

from ..detectors.opencv_detectors import DEFAULT_MODEL_DIR, YUNET_FILE, YUNET_URL


def main() -> int:
    os.makedirs(DEFAULT_MODEL_DIR, exist_ok=True)
    dst = os.path.join(DEFAULT_MODEL_DIR, YUNET_FILE)
    print(f"downloading {YUNET_URL}\n -> {dst}")
    urllib.request.urlretrieve(YUNET_URL, dst)
    size = os.path.getsize(dst)
    if size < 10000:
        print(f"download looks wrong ({size} bytes; probably a Git LFS pointer). "
              "Download the file manually from the opencv_zoo repo.", file=sys.stderr)
        return 1
    print(f"ok ({size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
