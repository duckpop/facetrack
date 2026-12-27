"""Tiny multi-target tracker: greedy IoU/centre matching + exponential smoothing.

Keeps IDs stable across frames so a drone can stick to "the same person", and
smooths jittery boxes and distances.  Pure Python.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .types import BBox, Detection


@dataclass
class Track:
    id: int
    bbox: BBox
    hits: int = 1
    missed: int = 0
    distances: Dict[str, float] = field(default_factory=dict)
    depth_age: Optional[int] = None    # frames since the two cameras last measured it


@dataclass
class TrackerConfig:
    iou_match: float = 0.2
    center_match: float = 1.0      # max centre jump, in multiples of the box width
    max_missed: int = 10           # frames to keep a track alive without a match
    min_hits: int = 2              # frames before a track is reported
    smooth: float = 0.5            # EMA factor for new measurements (1 = no smoothing)


class Tracker:
    def __init__(self, cfg: Optional[TrackerConfig] = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: Dict[int, Track] = {}
        self._next = 1

    def _cost(self, t: Track, d: Detection) -> Optional[float]:
        iou = t.bbox.iou(d.bbox)
        if iou >= self.cfg.iou_match:
            return 1.0 - iou
        jump = math.dist(t.bbox.center, d.bbox.center) / max(t.bbox.w, 1.0)
        if jump <= self.cfg.center_match:
            return 1.0 + jump
        return None

    def update(self, detections: List[Detection]) -> List[Tuple[Track, Detection]]:
        """Returns (track, detection) for every confirmed track matched this frame."""
        pairs = []
        for t in self.tracks.values():
            for i, d in enumerate(detections):
                c = self._cost(t, d)
                if c is not None:
                    pairs.append((c, t.id, i))
        pairs.sort()
        used_t, used_d, matched = set(), set(), []
        for _, tid, i in pairs:
            if tid in used_t or i in used_d:
                continue
            used_t.add(tid); used_d.add(i)
            t, d = self.tracks[tid], detections[i]
            a = self.cfg.smooth
            t.bbox = BBox(*(a * n + (1 - a) * o for n, o in zip(
                (d.bbox.x, d.bbox.y, d.bbox.w, d.bbox.h), (t.bbox.x, t.bbox.y, t.bbox.w, t.bbox.h))))
            t.hits, t.missed = t.hits + 1, 0
            matched.append((t, d))
        for tid, t in list(self.tracks.items()):
            if tid not in used_t:
                t.missed += 1
                if t.missed > self.cfg.max_missed:
                    del self.tracks[tid]
        for i, d in enumerate(detections):
            if i not in used_d:
                t = Track(self._next, d.bbox)
                self._next += 1
                self.tracks[t.id] = t
                matched.append((t, d))
        return [(t, d) for t, d in matched if t.hits >= self.cfg.min_hits]

    def smooth_distance(self, t: Track, d: Optional[float], key: str) -> Optional[float]:
        """EMA per track and per distance kind.  None keeps the last value."""
        if d is None:
            return t.distances.get(key)
        a = self.cfg.smooth
        old = t.distances.get(key)
        t.distances[key] = d if old is None else a * d + (1 - a) * old
        return t.distances[key]
