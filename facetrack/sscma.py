"""Parse results from a Seeed Grove Vision AI V2 (SSCMA firmware).

The module answers ``AT+INVOKE=...`` with JSON events like::

    {"type":1,"name":"INVOKE","code":0,"data":{"count":8,"perf":[8,365,0],
     "boxes":[[87,83,77,65,70,0]], "resolution":[240,240], "image":"<base64 jpeg>"}}

* boxes:     [x_center, y_center, w, h, score(0-100), target_id], in pixels of
             the image the model saw (e.g. 192x192 or 240x240).
* keypoints: [[box], [[x, y, score, target], ...]] for pose models.
* resolution is only sent by some firmware versions; otherwise pass the model
  input size yourself (or read it from the JPEG when RESULT_ONLY=0).

The parser is pure Python so it can also run on a Pi / companion computer.
``SSCMASerial`` (needs pyserial) drives the module over USB from a laptop.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional, Tuple

from .types import BBox, Detection

# COCO-17 keypoint order used by the YOLOv8-pose style models on SenseCraft.
COCO17 = {0: "nose", 1: "left_eye", 2: "right_eye", 3: "left_ear", 4: "right_ear"}

# What the Grove runs -> (target id -> label, label for every other id), for parse_invoke.
LABELS = {
    "face": ({}, "face"),
    "person": ({}, "person"),
    "pose": ({0: "person"}, "person"),
    "coco": ({0: "person"}, "ignore"),
}


def parse_invoke(
    msg: dict,
    labels: Optional[Dict[int, str]] = None,
    default_label: str = "face",
    min_kp_score: float = 0.3,
) -> Tuple[List[Detection], Optional[Tuple[int, int]]]:
    """Turn one INVOKE event (already json-decoded) into Detections.

    labels: target id -> "face" / "person" / anything else (ignored by the
    pipeline).  With a single-class face model leave it None.
    """
    data = msg.get("data", {})
    labels = labels or {}
    dets: List[Detection] = []
    for b in data.get("boxes", []) or []:
        x, y, w, h, score, target = (list(b) + [0] * 6)[:6]
        dets.append(Detection(BBox.from_center(x, y, w, h), score / 100.0,
                              labels.get(int(target), default_label)))
    for kp in data.get("keypoints", []) or []:
        box, pts = kp[0], kp[1] if len(kp) > 1 else []
        x, y, w, h, score, target = (list(box) + [0] * 6)[:6]
        lm = {}
        for i, p in enumerate(pts):
            name = COCO17.get(i)
            if name and len(p) >= 3 and p[2] / 100.0 >= min_kp_score:
                lm[name] = (float(p[0]), float(p[1]))
        dets.append(Detection(BBox.from_center(x, y, w, h), score / 100.0,
                              labels.get(int(target), "person"), lm))
    res = data.get("resolution")
    return dets, (int(res[0]), int(res[1])) if res else None


def iter_json_objects(buf: str):
    """Yield (obj, end index) for complete JSON objects in a serial text buffer."""
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(buf):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    yield json.loads(buf[start:i + 1]), i + 1
                except json.JSONDecodeError:
                    pass


class SSCMASerial:  # pragma: no cover - needs hardware
    """Minimal USB-serial client for a Grove Vision AI V2 plugged into a laptop."""

    def __init__(self, port: str, baud: int = 921600, timeout: float = 0.05):
        import serial  # pyserial
        self.ser = serial.Serial(port, baud, timeout=timeout)
        self.buf = ""

    def send(self, cmd: str) -> None:
        self.ser.write((cmd.strip() + "\r").encode())

    def start(self, with_image: bool = False) -> None:
        self.stop()
        time.sleep(0.2)
        # -1 = run forever, 0 = report every frame, 1 = results only
        self.send(f"AT+INVOKE=-1,0,{0 if with_image else 1}")

    def stop(self) -> None:
        self.send("AT+BREAK")

    def read_invokes(self) -> List[dict]:
        """The inference results (INVOKE events) that have arrived since the last call."""
        self.buf += self.ser.read(self.ser.in_waiting or 1).decode(errors="ignore")
        out, cut = [], 0
        for obj, end in iter_json_objects(self.buf):
            if obj.get("name") == "INVOKE" and obj.get("type") == 1:
                out.append(obj)
            cut = end
        self.buf = self.buf[cut:][-200000:]
        return out
