# Follow mode on a Raspberry Pi (on the drone)

The Pi rides on the drone with a camera. It runs facetrack, picks a person, and sends velocity + yaw commands to
the flight controller (ArduPilot, GUIDED mode) over a serial cable. It uses the same Python code as the laptop.

```
camera ──► Raspberry Pi (facetrack-webcam --mode follow --fly) ──UART MAVLink──► flight controller
                └── optional: JSON over Wi-Fi (--udp) to your laptop to watch it
```

**Not tested on a real Pi or drone yet.** Everything except the Pi camera driver and the real flight controller has
been run on a PC (including the exact MAVLink messages). Do the steps in order.

## 1. Hardware

* Raspberry Pi 5 (best) or Pi 4, 64-bit Raspberry Pi OS (Bookworm or newer).
* A camera: the Pi camera module (`--source picam`) or any USB webcam (`--source 0`).
* Optional: a second identical camera about 20 cm to the right, for real distance instead of an estimate. A Pi 5 has two
  camera connectors. See [STEREO.md](STEREO.md) (`--source picam0 --right-source picam1 --stereo stereo.json`).
* Wire the flight controller's TELEM2 port to the Pi's UART: FC TX to Pi GPIO15 (RX), FC RX to Pi GPIO14 (TX), GND
  to GND. Don't power the Pi from the TELEM port.
* On the Pi: `sudo raspi-config` → Interface Options → Serial Port → login shell **No**, serial hardware **Yes**,
  then reboot. The port is `/dev/serial0`.
* In ArduPilot (Mission Planner → Full Parameter List): `SERIAL2_PROTOCOL = 2` (MAVLink 2), `SERIAL2_BAUD = 921`
  (921600 baud). Write the parameters and reboot the FC.

## 2. Install

```bash
sudo apt update
sudo apt install -y git python3-venv libegl1 libgles2 python3-picamera2   # picamera2: only for the Pi camera module
git clone https://github.com/duckpop/facetrack.git && cd facetrack
python3 -m venv --system-site-packages .venv && source .venv/bin/activate   # system packages: picamera2
pip install -e ".[laptop,flight]"
pip install --no-deps mediapipe      # hand signs
facetrack-download-models
```

## 3. Check it sees you (no flying)

```bash
facetrack-webcam --source picam --width 640 --height 480 --dfov 66 --mode follow --headless --json
```

Use your camera's field of view (`--dfov`; Camera Module 3 is about 66°, wide is about 102°). You should see
JSON lines with `"mode": "follow"`, `"target": "face:1"` and a `distance_m`. Walk out of view: the target becomes
`"lost"` with `"search": "left"` or `"right"` and the command has `"searching": true`. Have a friend walk in while
you're gone: it must **not** lock onto them, even in similar clothes. Walk back in and face the camera: it should take
you back, with `"recognised_by": "face"` in the JSON (`"clothes"` means it couldn't judge your face).

It learns your face in the first second or so, so look at the camera when it locks on. Face recognition needs a face
about 21 pixels wide, which is roughly 4 m away at 640×480 with a 66° camera. For longer distances use
`--width 1280 --height 720`, which is slower.

To watch from your laptop over Wi-Fi, add `--udp <laptop-ip>:5005` and on the laptop run
`nc -ul 5005` (or read the UDP stream from your own script).

Expect roughly 10–20 frames a second at 640×480 on a Pi 5 and less on a Pi 4 (estimated, not measured). Recognising a
face takes [about 70 ms on a Pi 4](https://github.com/opencv/opencv_zoo/tree/main/benchmark), so it runs once a second
while following, and on at most one face per frame while searching.

## 4. Check the commands in the simulator (SITL)

On a laptop with ArduPilot SITL (`sim_vehicle.py -v ArduCopter --console --map`), take off in GUIDED, then:

```bash
facetrack-webcam --mode follow --mavlink udp:127.0.0.1:14550 --fly
```

`--fly` is what makes it **send** commands. Without it, facetrack only reads height and attitude from the FC.

## 5. Fly (props on only after 1–4 work)

```bash
facetrack-webcam --source picam --width 640 --height 480 --dfov 66 --headless \
    --mode follow --follow-distance 5 --follow-speed 0.3 --search-yaw 15 \
    --mavlink /dev/serial0 --mavlink-baud 921600 --mount-tilt 0 --fly
```

* Take off and hover in a normal mode, then switch to **GUIDED**. The FC only obeys facetrack in GUIDED; switching
  to LOITER or another mode is your instant kill switch. Commands also stop on their own about 3 s after the Pi stops.
* `--follow-speed` is the top speed in m/s (0.3 is a slow walk). `--accel` (default 0.5 m/s²) sets how gently it
  speeds up and slows down.
* `--follow-distance` uses the distance estimate (±10–25 %) unless you have [two cameras](STEREO.md). Leave extra room.
* `--search-yaw 0` makes it hover instead of turning when it loses you.
* Tripod and group modes work the same way (`--mode tripod`): the drone only turns and goes up/down.

The commands are body-frame velocity + yaw rate (`SET_POSITION_TARGET_LOCAL_NED`, `type_mask` 1479), the same
message the ESP32 firmware sends. Up/down error becomes climb rate (`--vertical climb`, default) or a gimbal pitch
rate (`--vertical gimbal`).

## Just the distance from the Grove (your own follow code)

Plug the Grove Vision AI V2 straight into the Pi by USB-C (no ESP32 needed) and flash a face model on it with
SenseCraft AI. Then:

```bash
pip install -e ".[grove]"
python examples/grove_distance.py /dev/ttyACM0
```

prints `1.29 m away, 5.2 deg right, +3.4 deg up/down` for every frame. In your own code:

```python
from facetrack.grove import GroveDistance
for r in GroveDistance("/dev/ttyACM0", model="face"):
    if r.found:
        r.distance_m, r.yaw_deg, r.pitch_deg      # metres; + = right; + = up
```

Pass `pose=CameraPose(height_m, tilt_down_deg)` (or call `set_pose()` with live values) to add method 2.
`facetrack-grove --port /dev/ttyACM0 --json` gives the same as JSON lines, and `--udp 127.0.0.1:5005` sends them to
another program.

## Hand gestures on the Pi

Hand signs are on by default, once mediapipe is installed (step 2). At the start it logs `hand signs on`, or
`HAND SIGNS OFF` and why. They need a camera image on the Pi (Pi camera or USB webcam), not the Grove.

* In follow mode only the fist works: it switches to tripod (or group) mode. From there a thumbs up starts following again.
* **A thumbs up makes the drone fly forward and back after that person**, also with `--fly`. In tripod and group mode anyone in
  view can do it. If you don't want that, add `--gestures off`.
* The hand model runs on every frame. If the Pi gets too slow, `--gestures off` is the first thing to try.

The Grove can't do the finger target (no hand-landmark model, one model at a time). SenseCraft has a
rock-paper-scissors gesture model for it ("paper" = open palm), but it replaces the face model while it runs.

## Using ROS 2 on the Pi instead

Install Ubuntu Server for Raspberry Pi and ROS 2 (same steps as docs/ROS2.md), then
`ros2 launch facetrack_ros facetrack.launch.py mode:=follow show_window:=false`. The node publishes the command on
`/facetrack/cmd` (`geometry_msgs/Twist`: `linear.x` forward, `linear.z` up, `angular.z` yaw left). To fly with it,
you need MAVROS and something that forwards `/facetrack/cmd` to `/mavros/setpoint_velocity/cmd_vel_unstamped`
in the body frame. The plain Python route above is simpler and is what this guide recommends.
