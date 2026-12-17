"""Read camera height / attitude / rangefinders from a flight controller or SITL
over MAVLink (laptop / companion side; needs pymavlink).  The ESP32 firmware
does the same thing in C++.

Sources, best first:
* height: downward DISTANCE_SENSOR (lidar/sonar, true height above ground),
          else GLOBAL_POSITION_INT.relative_alt (height above the takeoff point,
          correct only on flat ground)
* tilt/roll: GIMBAL_DEVICE_ATTITUDE_STATUS (earth-frame, stabilised gimbal),
          else ATTITUDE + the fixed mount angle
* forward DISTANCE_SENSOR: used as the optional rangefinder cue
"""

from __future__ import annotations

import math
import time
from typing import Optional

from .geometry import CameraPose, pose_from_flight_controller

MAV_SENSOR_ROTATION_NONE = 0        # forward
MAV_SENSOR_ROTATION_PITCH_270 = 25  # down
STALE_S = 1.0


class FlightLink:  # pragma: no cover - needs a vehicle or SITL
    def __init__(self, url: str, mount_tilt_down_deg: float = 0.0, baud: int = 57600):
        from pymavlink import mavutil
        self.m = mavutil.mavlink_connection(url, baud=baud, source_system=255, source_component=191)
        self.mount = mount_tilt_down_deg
        self.v = {}

    def _set(self, k, val):
        self.v[k] = (val, time.time())

    def _get(self, k):
        val = self.v.get(k)
        return val[0] if val and time.time() - val[1] < STALE_S else None

    def poll(self) -> None:
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                return
            t = msg.get_type()
            if t == "ATTITUDE":
                self._set("pitch", math.degrees(msg.pitch))
                self._set("roll", math.degrees(msg.roll))
            elif t == "GLOBAL_POSITION_INT":
                self._set("rel_alt", msg.relative_alt / 1000.0)
            elif t == "DISTANCE_SENSOR":
                d = msg.current_distance / 100.0
                if msg.min_distance / 100.0 <= d <= msg.max_distance / 100.0:
                    if msg.orientation == MAV_SENSOR_ROTATION_PITCH_270:
                        self._set("agl", d)
                    elif msg.orientation == MAV_SENSOR_ROTATION_NONE:
                        self._set("fwd", d)
            elif t == "GIMBAL_DEVICE_ATTITUDE_STATUS":
                w, x, y, z = msg.q
                self._set("gimbal_pitch", math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))))

    def height_m(self) -> Optional[float]:
        agl = self._get("agl")
        return agl if agl is not None else self._get("rel_alt")

    def pose(self) -> Optional[CameraPose]:
        h = self.height_m()
        if h is None or self._get("pitch") is None:
            return None
        return pose_from_flight_controller(h, self._get("pitch"), self._get("roll"), self.mount,
                                           self._get("gimbal_pitch"))

    def forward_range_m(self) -> Optional[float]:
        return self._get("fwd")
