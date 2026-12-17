"""Turns an aim error into rate commands for a gimbal or a drone.  Pure Python.

The camera is assumed fixed to the drone (or on a pitch-only gimbal):
* yaw error   -> drone yaw rate
* pitch error -> gimbal pitch rate, or (with a fixed camera) climb/descend
* distance    -> optional forward/back speed to hold a standoff distance

Output is plain numbers; something else (MAVLink, ROS twist, serial) sends them.
SAFETY: start with props off, low gains and tight limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .types import Aim


@dataclass
class ControlConfig:
    kp_yaw: float = 1.5           # deg/s per deg of error
    kd_yaw: float = 0.1
    kp_pitch: float = 1.5
    kd_pitch: float = 0.1
    deadband_deg: float = 2.0     # don't react to errors smaller than this
    max_yaw_rate_dps: float = 45.0
    max_pitch_rate_dps: float = 30.0
    hold_distance_m: Optional[float] = None   # None = don't move forward/back
    kp_distance: float = 0.4      # m/s per metre of distance error
    max_speed_mps: float = 1.0
    lost_timeout_s: float = 0.5   # zero the command if no target for this long


@dataclass
class Command:
    valid: bool
    yaw_rate_dps: float = 0.0      # + = turn right (clockwise seen from above)
    pitch_rate_dps: float = 0.0    # + = tilt camera up
    forward_mps: float = 0.0       # + = move toward the target


def _clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


def _dead(v: float, band: float) -> float:
    if abs(v) <= band:
        return 0.0
    return v - band if v > 0 else v + band


class AimController:
    def __init__(self, cfg: Optional[ControlConfig] = None):
        self.cfg = cfg or ControlConfig()
        self._prev: Optional[tuple] = None
        self._last_seen: Optional[float] = None

    def reset(self) -> None:
        self._prev = None

    def update(self, aim: Optional[Aim], distance_m: Optional[float], t: float) -> Command:
        c = self.cfg
        if aim is None:
            if self._last_seen is None or t - self._last_seen > c.lost_timeout_s:
                self.reset()
            return Command(valid=False)
        ey = _dead(aim.yaw_deg, c.deadband_deg)
        ep = _dead(aim.pitch_deg, c.deadband_deg)
        dy = dp = 0.0
        if self._prev is not None:
            pt, pey, pep = self._prev
            dt = t - pt
            if dt > 1e-3:
                dy, dp = (ey - pey) / dt, (ep - pep) / dt
        self._prev = (t, ey, ep)
        self._last_seen = t
        fwd = 0.0
        if c.hold_distance_m is not None and distance_m is not None:
            fwd = _clamp(c.kp_distance * (distance_m - c.hold_distance_m), c.max_speed_mps)
        return Command(
            valid=True,
            yaw_rate_dps=_clamp(c.kp_yaw * ey + c.kd_yaw * dy, c.max_yaw_rate_dps),
            pitch_rate_dps=_clamp(c.kp_pitch * ep + c.kd_pitch * dp, c.max_pitch_rate_dps),
            forward_mps=fwd,
        )
