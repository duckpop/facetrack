"""Minimal receiver for --udp output: prints distance and how to turn.

    python examples/udp_listen.py 5005
Use it as a template for your own ground-station / flight script.
"""
import json
import socket
import sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", port))
print(f"listening on udp {port}")
while True:
    msg = json.loads(sock.recv(65535))
    if msg.get("yaw_deg") is None:
        print("no target")
        continue
    dist = msg.get("distance_m")
    print(f"{msg['target']:>8}  distance {dist if dist is not None else '?'} m   "
          f"turn {msg['direction'] if 'direction' in msg else ''}  (yaw {msg['yaw_deg']:+.1f}, pitch {msg['pitch_deg']:+.1f})")
