"""Log the ESP32 firmware's USB output (one JSON line per frame) to CSV, and
optionally forward it over UDP, e.g. during bench tests or tethered flights.

    facetrack-serial-log --port /dev/ttyACM0 --csv flight1.csv
    facetrack-serial-log --port COM5 --csv bench.csv --udp 127.0.0.1:5005
"""

from __future__ import annotations

import argparse
import csv
import json
import socket
import sys

FIELDS = ["t", "n", "target", "distance_m", "yaw_deg", "pitch_deg", "offset_x_px", "offset_y_px",
          "dist_method1", "dist1_m", "dist_method2", "dist2_m",
          "cmd_valid", "yaw_rate_dps", "pitch_rate_dps", "forward_mps", "inference_ms"]


def row_from_esp32(d: dict) -> list:
    off = d.get("offset_px") or ["", ""]
    ds = list((d.get("distances") or {}).items())[:2] + [("", ""), ("", "")]
    cmd = d.get("cmd") or {}
    perf = d.get("perf_ms") or ["", "", ""]
    def v(x):
        return "" if x is None else x
    return [d.get("t"), d.get("n"), d.get("target"), v(d.get("distance_m")), v(d.get("yaw_deg")),
            v(d.get("pitch_deg")), off[0], off[1], ds[0][0], ds[0][1], ds[1][0], ds[1][1],
            int(bool(cmd.get("valid"))) if cmd else "", cmd.get("yaw_rate_dps", ""),
            cmd.get("pitch_rate_dps", ""), cmd.get("forward_mps", ""), perf[1]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv", help="CSV file to write")
    ap.add_argument("--udp", help="forward each JSON line to HOST:PORT")
    ap.add_argument("--quiet", action="store_true", help="don't echo lines to the terminal")
    a = ap.parse_args(argv)
    import serial  # pyserial
    ser = serial.Serial(a.port, a.baud, timeout=1)
    f = w = None
    if a.csv:
        f = open(a.csv, "w", newline="")
        w = csv.writer(f)
        w.writerow(FIELDS)
    udp = None
    if a.udp:
        host, port = a.udp.rsplit(":", 1)
        udp = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port)))
    try:
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not a.quiet:
                print(line, flush=True)
            if udp:
                udp[0].sendto(line.encode(), udp[1])
            if w and "t" in d:
                w.writerow(row_from_esp32(d))
                f.flush()
    except KeyboardInterrupt:
        pass
    finally:
        if f:
            f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
