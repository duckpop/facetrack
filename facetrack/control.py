"""Turns an aim error into rate commands for a drone (or gimbal).  Pure Python.

The camera is assumed fixed to the drone (or on a pitch-only gimbal):
* yaw error   -> drone yaw rate
* pitch error -> climb/descend (vertical="climb", default), or gimbal pitch rate ("gimbal")
* distance    -> forward/back speed to keep ``follow_distance_m``, in follow mode only

Modes (see pipeline.MODES):
* follow: yaw + up/down + forward/back, gently (speed and acceleration limits).  When the
          person is lost it turns on the spot (``search_yaw_dps``) the way they were last seen.
* tripod, group: yaw + up/down only, never forward/back.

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
    kp_pitch: float = 1.5         # gimbal: deg/s per deg
    kd_pitch: float = 0.1
    deadband_deg: float = 2.0     # don't react to errors smaller than this
    max_yaw_rate_dps: float = 45.0
    max_pitch_rate_dps: float = 30.0
    vertical: str = "climb"       # climb | gimbal | off : what the up/down error drives
    kp_climb: float = 0.03        # m/s per degree of up/down error
    max_climb_mps: float = 0.5
    follow_distance_m: float = 4.0   # follow mode keeps this distance
    kp_distance: float = 0.4      # m/s per metre of distance error
    max_speed_mps: float = 0.5    # follow speed limit ("follow slowly")
    max_accel_mps2: float = 0.5   # how fast forward/climb speed may change (smooth starts/stops)
    search_yaw_dps: float = 20.0  # follow mode, person lost: turn on the spot at this rate (0 = off)
    lost_timeout_s: float = 0.5   # zero the command (or start searching) after this long without a target
    hold_distance_m: Optional[float] = None   # old name for follow_distance_m

    def __post_init__(self):
        if self.hold_distance_m is not None:
            self.follow_distance_m = self.hold_distance_m


@dataclass
class Command:
    valid: bool
    yaw_rate_dps: float = 0.0      # + = turn right (clockwise seen from above)
    pitch_rate_dps: float = 0.0    # + = tilt camera up (vertical="gimbal")
    forward_mps: float = 0.0       # + = move toward the target (follow mode)
    climb_mps: float = 0.0         # + = go up (vertical="climb")
    searching: bool = False        # follow mode: turning to find the lost person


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
        self._t: Optional[float] = None
        self._fwd = 0.0
        self._climb = 0.0

    def reset(self) -> None:
        self._prev = None

    def _slew(self, cur: float, want: float, t: float) -> float:
        a = self.cfg.max_accel_mps2
        if a <= 0:
            return want
        step = a * max(0.0, t - self._t) if self._t is not None else 0.0   # first frame: start from rest
        return cur + _clamp(want - cur, step)

    def update(self, aim: Optional[Aim], distance_m: Optional[float], t: float,
               mode: str = "tripod", search_dir: int = 0) -> Command:
        c = self.cfg
        if aim is None:
            lost_long = self._last_seen is None or t - self._last_seen > c.lost_timeout_s
            if lost_long:
                self.reset()
            if mode == "follow" and search_dir and c.search_yaw_dps > 0 and lost_long:
                fwd, climb = self._slew(self._fwd, 0.0, t), self._slew(self._climb, 0.0, t)
                self._fwd, self._climb, self._t = fwd, climb, t
                return Command(valid=True, yaw_rate_dps=search_dir * min(c.search_yaw_dps, c.max_yaw_rate_dps),
                               forward_mps=fwd, climb_mps=climb, searching=True)
            self._fwd = self._climb = 0.0
            self._t = t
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
        want_fwd = 0.0
        if mode == "follow" and distance_m is not None:
            want_fwd = _clamp(c.kp_distance * (distance_m - c.follow_distance_m), c.max_speed_mps)
        want_climb = _clamp(c.kp_climb * ep, c.max_climb_mps) if c.vertical == "climb" else 0.0
        pitch_rate = (_clamp(c.kp_pitch * ep + c.kd_pitch * dp, c.max_pitch_rate_dps)
                      if c.vertical == "gimbal" else 0.0)
        self._fwd, self._climb = self._slew(self._fwd, want_fwd, t), self._slew(self._climb, want_climb, t)
        self._t = t
        return Command(
            valid=True,
            yaw_rate_dps=_clamp(c.kp_yaw * ey + c.kd_yaw * dy, c.max_yaw_rate_dps),
            pitch_rate_dps=pitch_rate,
            forward_mps=self._fwd,
            climb_mps=self._climb,
        )
