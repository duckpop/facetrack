"""Print how far the person is, using a Grove Vision AI V2 plugged into this computer by USB.

    pip install -e ".[grove]"            # pyserial
    python examples/grove_distance.py /dev/ttyACM0

Put your own follow logic where it says so.
"""
import sys

from facetrack.grove import GroveDistance

port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
for r in GroveDistance(port, model="face"):
    if not r.found:
        print("no one in view")
        continue
    side = "right" if r.yaw_deg > 0 else "left"
    print(f"{r.distance_m:.2f} m away, {abs(r.yaw_deg):.1f} deg {side}, {r.pitch_deg:+.1f} deg up/down")
    # --- your follow code here: r.distance_m, r.yaw_deg, r.pitch_deg ---
