"""Download the models to ~/.cache/facetrack/: YuNet face detector (~230 kB), SFace face
recognition (~37 MB) and hand gestures (~8 MB)."""

from __future__ import annotations

import os
import sys
import urllib.request

from ..models import MODEL_DIR, MODELS, is_model


def main() -> int:
    os.makedirs(MODEL_DIR, exist_ok=True)
    rc = 0
    for name, (what, url) in MODELS.items():
        dst = os.path.join(MODEL_DIR, name)
        if is_model(dst):
            print(f"{what}: already there ({dst})")
            continue
        print(f"{what}: downloading {url}\n -> {dst}")
        try:
            urllib.request.urlretrieve(url, dst + ".part")   # an interrupted download is not mistaken for the model
            os.replace(dst + ".part", dst)
        except OSError as e:
            print(f"  failed: {e}", file=sys.stderr)
            rc = 1
            continue
        if is_model(dst):
            print(f"  ok ({os.path.getsize(dst)} bytes)")
        else:
            print(f"  download looks wrong ({os.path.getsize(dst)} bytes; probably a Git LFS pointer). "
                  "Download the file manually.", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
