# facetrack

Finds people's faces in a camera image, puts boxes around them, and returns:

1. **Approximate distance** to each face, from two independent methods (plus a fused value).
2. **Where the face is and how to turn** to centre it: pixel offset from the image centre,
   and the exact **yaw / pitch angles** the camera must rotate. It also gives the same for
   the box around a group, and rate commands for a drone or gimbal.

## Flight modes

| Mode | Who it tracks | How the drone moves | Hand gestures |
|---|---|---|---|
| `follow` | the **first person it sees**, and nobody else. If they leave, it waits for them; it recognises them again by the colours of their clothes | turns, goes up/down, and moves **slowly** forward/back to keep `--follow-distance` (default 4 m, top speed 0.5 m/s). When the person is lost it **turns on the spot** toward where they were last seen until it finds them | none |
| `tripod` (default) | one person, whoever is there (keeps the same one while visible) | turns and goes up/down only, never forward/back | **point**: your fingertip counts like a second person, so the camera centres the box around you *and* your finger. A finger with no person = no tracking. **Open palm** held ~0.6 s = photo |
| `group` | everyone: centres the box around all faces | turns and goes up/down only | **open palm** photo only |

Switch instantly with keys **1** (follow), **2** (tripod), **3** (group) in the window (a bar at the top shows the active mode), `--mode follow|tripod|group` at start, `MODE FOLLOW` on the ESP32's USB serial, or
`ros2 topic pub --once /facetrack/set_mode std_msgs/msg/String "{data: follow}"` in ROS 2. **R** (or `RESET`,
or `/facetrack/reset_lock`) makes follow mode forget its person and lock onto the next one.
Follow mode is meant to run on a Raspberry Pi on the drone: see [docs/RASPBERRY_PI.md](docs/RASPBERRY_PI.md).

It works with **any camera** because everything is computed from a camera model that you
can build from whatever specs you have. The same core runs in three places:

| Where | Detector | Geometry runs on | Output |
|---|---|---|---|
| Laptop (`facetrack-webcam`) | OpenCV YuNet (or Haar), optional HOG body detector | Python core | window + JSON lines |
| Grove Vision AI V2 over USB (`facetrack-grove`) | SSCMA model on the Himax chip | Python core on the laptop | window + JSON lines |
| Drone: Grove Vision AI V2 + XIAO ESP32S3 (`firmware/esp32_face_aim`) | SSCMA model on the Himax chip | C++ port on the ESP32 | MAVLink to the flight controller + JSON over USB |
| ROS 2 (`ros2/facetrack_ros`) | OpenCV | Python core | topics |

```
detector (any) ──► Detection list ──► FaceTrackPipeline ──► FrameResult ──► AimController ──► Command
                    (boxes, landmarks)   camera model,        faces, distances,   P+D, deadband,     yaw/pitch rate,
                                         tracker, mode        yaw/pitch, group    limits, smoothing  climb, forward speed
```

The core in `facetrack/` (`camera`, `geometry`, `tracker`, `pipeline`, `control`, `sscma`, `types`)
is **pure Python with no dependencies**: no camera, window or serial I/O. That is why wrapping it as a
ROS 2 node is about 100 lines (`ros2/facetrack_ros/facetrack_ros/node.py`).

---

## Laptop quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[laptop]"
facetrack-download-models          # YuNet face model, ~230 kB (gives eye landmarks)
facetrack-webcam                   # default webcam, generic 70° diagonal FOV
```

Keys: `q` quit · `g` next mode (follow / tripod / group) · `r` follow a new person · `1`–`9` lock onto a track id ·
`k` self-calibrate (see below) · `s` save the camera model to `camera.json`.

Useful flags:

```bash
facetrack-webcam --dfov 78                 # your webcam's FOV from its spec sheet
facetrack-webcam --calib camera.json       # a calibration file (best)
facetrack-webcam --persons                 # add the body detector -> body-height cue + feet for method 2
facetrack-webcam --persons --cam-height 1.1 --cam-tilt 10   # camera on a tripod: enables method 2
facetrack-webcam --persons --mavlink udp:127.0.0.1:14550    # live height/attitude from a drone or ArduPilot SITL
facetrack-webcam --mode group              # aim at the middle of everyone
facetrack-webcam --gestures                 # tripod mode: finger joins you in the shot, open palm = photo (needs mediapipe, see docs/ROS2.md)
facetrack-webcam --mode follow --follow-distance 5 --follow-speed 0.3   # follow one person, slowly
facetrack-webcam --json --headless         # just print results (pipe into anything)
facetrack-webcam --source clip.mp4 --save out.mp4
facetrack-webcam --source photo.jpg --save out.jpg
```

### Telling it about the camera

The resolution is always read from the actual stream. The optics come from the first of these you give:

| You know… | Flag |
|---|---|
| A checkerboard calibration | `--calib camera.json` (or an OpenCV `.yaml`) |
| Lens focal length and sensor size | `--focal-mm 3.6 --sensor-w-mm 3.674` |
| Lens focal length and pixel size | `--focal-mm 3.6 --pixel-um 1.4` |
| Field of view | `--hfov 62`, `--vfov 48` or `--dfov 70` |
| Nothing | `--preset generic_webcam` (default) or another entry in `camera.PRESETS` |

Webcams don't report their lens FOV to the computer, so no program can read it automatically. Two ways to get it right:

* **Checkerboard (accurate):** `facetrack-calibrate --source 0 --square-mm 24 -o camera.json`.
  Show a printed 9×6-inner-corner board from ~15 angles, pressing SPACE for each, then C.
* **Ten-second self-calibration:** `facetrack-webcam --known-distance 1.0`, stand exactly 1 m
  from the camera facing it, press `k`, then `s` to save. This also absorbs your detector's box size.

### Output (one JSON line per frame with `--json`)

```json
{"t": 3.21, "n": 2, "target": "face:1", "yaw_deg": -4.1, "pitch_deg": 7.8,
 "direction": "left 4.1°, up 7.8°",
 "distance_m": 6.02, "method1_size_m": 6.3, "method2_ground_m": 5.9,
 "faces": [{"id": 1, "center": [512.0, 233.0], "offset_px": [-128.0, -127.0],
            "yaw_deg": -4.1, "pitch_deg": 7.8,
            "distance_m": 6.02, "method1_size_m": 6.3, "method2_ground_m": 5.9,
            "rangefinder_m": null, "ground_distance_m": 5.4,
            "cues": {"ipd": 6.1, "face_width": 6.5, "face_height": 6.4, "body_height": 6.2, "ground_plane": 5.9},
            "guessed": false}, ...],
 "group": {"count": 2, "yaw_deg": 1.2, "pitch_deg": 6.9, "distance_m": 2.10},
 "cmd": {"valid": true, "yaw_rate_dps": -3.2, "pitch_rate_dps": 8.7, "forward_mps": 0.0}}
```

### Easy formats for testing and flying

| Flag / tool | What you get |
|---|---|
| `--json` | one JSON line per frame on stdout (above) |
| `--csv run1.csv` | one row per frame: `t, n_faces, target, distance_m, method1_size_m, method2_ground_m, ground_distance_m, yaw_deg, pitch_deg, offset_x_px, offset_y_px`, one `cue_*_m` column per cue, `cam_height_m, cam_tilt_deg`, and the command (open in Excel or plot it) |
| `--udp 127.0.0.1:5005` | the same JSON line sent over UDP to any program or ground station (`examples/udp_listen.py` is a receiver to copy) |
| `facetrack-serial-log --port COM5 --csv flight1.csv` | logs the ESP32's USB output to the same kind of CSV, and can forward it with `--udp` |

All of these work with `facetrack-webcam` and `facetrack-grove`. Distances are in metres from the camera to the face, angles are in degrees, and empty or `null` means "no target / can't tell".

Signs: **yaw + = turn right, pitch + = tilt up**. `offset_px` is from the principal point, with +x right and +y down.

### Use it from your own code

```python
from facetrack import CameraModel, FaceTrackPipeline, Detection, BBox

cam = CameraModel.from_fov(1280, 720, dfov_deg=70)            # or from_sensor / from_calibration ...
pipe = FaceTrackPipeline(cam)
res = pipe.process([Detection(BBox(600, 300, 80, 100), 0.9, "face")], timestamp)
res.target.yaw_deg, res.target.pitch_deg, res.target_distance_m
```

Any detector works: produce `Detection`s (label `"face"` or `"person"`, optional landmarks
`left_eye`, `right_eye`, `nose`, `left_ear`, `right_ear`).

---

## How the numbers are computed

**Angles.** Each pixel is turned into an undistorted camera ray `(x, y, 1)`. Then
`yaw = atan2(x, 1)` and `pitch = atan2(-y, √(x²+1))`. These are the exact rotations for a
yaw-then-pitch mount (drone yaw plus camera tilt), not the small-angle `offset/f` shortcut, so they
stay right at the edges of wide lenses.

**Distance: two independent methods.**

*Method 1, body size* (`method1_size_m`). Each cue measures the *angle* that a body feature of known average size
spans, then uses `D = S / (2·tan(θ/2))`. Every cue that's available is fused (inverse-variance) into one number:

| Cue | Assumed size | Needs | Typical error |
|---|---|---|---|
| `ipd`: eye-to-eye | 63 mm | eye landmarks (YuNet, or a pose model on the Grove) | ±10–15 % |
| `face_width` | 150 mm | any face detector | ±15–20 % |
| `body_height` | 1.70 m | person box, whole body in frame | ±15–25 % |
| `face_height` | 0.20 m (set per detector) | any face detector | ±25 % |

*Method 2, ground plane* (`method2_ground_m`). This makes no assumption about how big the person is. Instead it uses the camera's
**height above the ground** and its **tilt** (live from the flight controller, or set with `--cam-height` / `--cam-tilt`).
The ray through the person's **feet** hits the ground at `G = height / tan(angle below horizon)`.
`ground_distance_m` is that horizontal distance, and `method2_ground_m` converts it to the camera-to-face distance so it can be compared
with method 1. If the feet aren't visible, it falls back to the face ray and an assumed standing face height of 1.6 m
(`ground_plane_face`). That fallback is weaker and only used when the camera is at least 1 m above or below face height.
Method 2 is most accurate when looking down steeply (drone above, person within a few times its altitude).
Its error grows quickly at shallow angles, and the reported uncertainty accounts for that.

*Optional rangefinder* (`rangefinder_m`). A forward ToF/LiDAR reading is used when the target is inside its beam.

`distance_m` is the best overall value: method 1, method 2 and the rangefinder, each weighted by its uncertainty. `cues`
lists every individual measurement. All distances are smoothed over time per tracked person.

---

## Grove Vision AI V2 + ESP32 (the drone side)

See **[docs/EMBEDDED.md](docs/EMBEDDED.md)** for wiring, which models to flash, the firmware, calibration, and MAVLink.
In short: the Himax chip runs the neural network, and the XIAO ESP32S3 reads boxes over I2C, runs
`aimcore.h` (a C++ port of this core, tested against the Python version), and sends yaw-rate,
gimbal-pitch and optional forward-speed commands to an ArduPilot flight controller.

You can test the module on the laptop first by plugging it in by USB:

```bash
pip install -e ".[laptop,grove]"
facetrack-grove --port /dev/ttyACM0 --model face --image     # COMx on Windows
```

## ROS 2

`ros2/facetrack_ros` is a ROS 2 package with a webcam node, the facetrack node (image topic or Grove-over-USB input)
and a launch file. It has been built and tested on ROS 2 Lyrical / Ubuntu 26.04. **Step-by-step guide: [docs/ROS2.md](docs/ROS2.md).**

```bash
cd ~/ros2_ws/src && git clone https://github.com/duckpop/facetrack.git && cd .. && colcon build --symlink-install
source install/setup.bash && ros2 launch facetrack_ros facetrack.launch.py
```

## Tests

```bash
pip install -e ".[dev]" pymavlink
pytest            # core maths, pipeline, SSCMA parsing, and C++ firmware vs Python parity (needs g++)
firmware/host_test/run_host_test.sh   # runs the real ESP32 sketch on your PC against a fake Grove
```

## Read before flying

**[docs/LIMITATIONS.md](docs/LIMITATIONS.md)** covers how accurate this is, what can go wrong, and how to test
safely. The MAVLink output is **off by default**.
