# facetrack

## 0. In short

A face-tracking library that tells a drone or camera gimbal how far away each person is and how far to turn to keep them centred. It runs in Python on a laptop, Raspberry Pi or ROS 2, and in C++ on an ESP32 beside a Grove Vision AI V2 camera. On synthetic test faces its distance cues are within 2% of the truth.

## 1. The problem

![A drawing, not a real capture, of what facetrack reports for one frame: two faces boxed with their distances, the turn that centres the group, and the outputs it sends on.](docs/images/what-it-reports.svg)

<!-- PICTURE NEEDED: a photo or short GIF of the drone or gimbal following a person, or a real camera view with the boxes and distances drawn on it -->

A camera that follows a person, such as a drone filming you or a gimbal on a tripod, needs two answers on every frame: which way to turn, and how far away the person is. A face detector only gives a box in pixels. Turning pixels into angles depends on the lens, and a box's size says little about distance unless you know both the camera and roughly how big the person is. On a small drone all of this has to run on a microcontroller next to the camera, with no laptop on board, and a wrong command can crash the drone.

## 2. What I built

A Python library and ESP32 firmware that turn face and body boxes from any detector into distances, exact aim angles and rate commands for a drone or gimbal.

- Three modes: follow one person, tripod (turn and climb only) or group (centre everyone), switched with keys 1 to 3, over serial or in ROS 2
- Distance from two independent methods: known body sizes, and the ground plane from the camera's height and tilt
- Exact yaw and pitch angles from a camera model built from a calibration, the lens specs or just a field of view
- A webcam app with JSON, CSV and UDP output, a ROS 2 package and a follow mode for a Raspberry Pi on the drone
- Firmware for a XIAO ESP32S3 that reads a Grove Vision AI V2 over I2C and sends MAVLink to ArduPilot (off by default)
- Hand gestures: a fist switches to tripod mode (or group mode with several people), thumbs up makes it follow you, two fingers start or stop a video, an open palm takes a photo, and pointing brings your finger into the shot

## 3. How it works

![The drone path (camera, Grove Vision AI V2, XIAO ESP32S3, ArduPilot), the laptop path (webcam, OpenCV detector, Python core, outputs) and the steps inside the core on every frame.](docs/images/how-it-works.svg)

A detector, whichever one fits the hardware, gives boxes and, when it can, eye and foot positions. The core turns each pixel into a camera ray, so the yaw and pitch it reports are the exact rotations for a drone's yaw plus a camera tilt, not the small-angle shortcut that drifts at the edges of wide lenses. Distance comes from two methods that fail in different ways. Method 1 compares the angle a face, the eye spacing or a whole body spans with its average real size. Method 2 needs no size at all: it meets the ray through the person's feet with the ground, using the camera's height and tilt. Both are weighted by their uncertainty, fused and smoothed per person, and a P+D controller with a deadband and rate limits turns the aim into yaw-rate, pitch and speed commands.

I kept the core pure Python with no dependencies and no camera, window or serial code. That makes the same code the webcam app, the Grove-over-USB app and a ROS 2 node. For the drone I ported the core to one C++ header (`aimcore.h`) rather than run Python on the flight side, and tested it by compiling it with g++ and checking it against the Python core on the same inputs. The neural network runs on the Grove's Himax chip, which leaves the ESP32 only the geometry and the controller.

### How the numbers are computed

**Angles.** Each pixel is turned into an undistorted camera ray `(x, y, 1)`. Then `yaw = atan2(x, 1)` and `pitch = atan2(-y, √(x²+1))`. These are the exact rotations for a yaw-then-pitch mount (drone yaw plus camera tilt).

**Method 1, body size** (`method1_size_m`). Each cue measures the angle that a body feature of known average size spans, then uses `D = S / (2·tan(θ/2))`. Every cue that's available is fused (inverse-variance) into one number:

| Cue | Assumed size | Needs | Typical error |
|---|---|---|---|
| `ipd`: eye-to-eye | 63 mm | eye landmarks (YuNet, or a pose model on the Grove) | ±10–15 % |
| `face_width` | 150 mm | any face detector | ±15–20 % |
| `body_height` | 1.70 m | person box, whole body in frame | ±15–25 % |
| `face_height` | 0.20 m (set per detector) | any face detector | ±25 % |

**Method 2, ground plane** (`method2_ground_m`). This makes no assumption about how big the person is. It uses the camera's height above the ground and its tilt (live from the flight controller, or set with `--cam-height` / `--cam-tilt`). The ray through the person's feet hits the ground at `G = height / tan(angle below horizon)`. `ground_distance_m` is that horizontal distance, and `method2_ground_m` converts it to the camera-to-face distance so it can be compared with method 1. If the feet aren't visible, it falls back to the face ray and an assumed standing face height of 1.6 m (`ground_plane_face`), only when the camera is at least 1 m above or below face height. Method 2 is most accurate when looking down steeply, and its error grows quickly at shallow angles; the reported uncertainty accounts for that.

**Optional rangefinder** (`rangefinder_m`). A forward ToF or LiDAR reading is used when the target is inside its beam.

`distance_m` is the best overall value: method 1, method 2 and the rangefinder, each weighted by its uncertainty. `cues` lists every individual measurement. All distances are smoothed over time per tracked person.

## 4. Results

These come from the [test suite I used during development](https://github.com/duckpop/facetrack/tree/38861c2/tests) and from the library's own maths, run on synthetic faces and scenes. I haven't yet measured distance against a tape measure or the frame rate on the Pi or the Grove.

| What was measured | Result | Compared with |
|---|---|---|
| Distance from face width and from eye spacing, on synthetic faces | within 2% | the true distance the face was drawn at |
| Ground-plane distance (method 2), on a synthetic scene | within 1% | the true distance |
| ESP32 C++ core against the Python core | the same results within 0.02%, angles within 0.002° | the Python core on the same inputs |
| Test suite | 53 passed, 3 skipped (pymavlink and the gesture test model not installed) | 56 tests |
| Face-width distance at 4 m when the box is 1 pixel off | −2.8% to +3.0% on a 1280×720 webcam, −9.1% to +11.1% on the Grove's 192×192 input | the two cameras against each other |

![The distance error from the face-width cue when the detector's box is 1 pixel too narrow or too wide, for a 1280×720 webcam and the Grove's 192×192 model input.](docs/images/pixel-error.png)

The maths and the C++ port agree with the truth and with each other. The chart shows why the second method matters on the Grove: at its small input, one pixel moves the face-width estimate by about 10% at 4 m, and past about 7.9 m the face is under 4 pixels wide and the cue is skipped. (The chart uses the 62° OV5647 Grove preset and a 70° webcam; a wider lens makes it worse.) Next I'll measure distance error against a tape measure from 2 to 10 m, and frames per second on the laptop, the Pi and the Grove.

## 5. What I learned and what's next

Distance was the hard part: a face box alone is a weak cue, especially at 192×192, which is why the size-free ground-plane method and the uncertainty weighting exist. Writing the C++ port against parity tests from the start made the drone side far easier to trust than testing it in the air. Not tested yet: a live webcam with YuNet, the real Grove module, the ESP32 toolchain, ArduPilot SITL and any flight. Those come next, in that order, before anything flies.

## Run it yourself

### Read before flying

**[docs/LIMITATIONS.md](docs/LIMITATIONS.md)** covers how accurate this is, what can go wrong, and how to test safely. The MAVLink output is **off by default**.

### Laptop quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[laptop]"
facetrack-download-models          # YuNet face detector (~230 kB), SFace face recognition (~37 MB), gestures (~8 MB)
facetrack-webcam                   # default webcam, generic 70° diagonal FOV
```

Keys: `1` follow · `2` tripod · `3` group · `g` next mode · `r` follow a new person · `q` quit · `k` self-calibrate (see below) · `s` save the camera model to `camera.json`.

Useful flags:

```bash
facetrack-webcam --dfov 78                 # your webcam's FOV from its spec sheet
facetrack-webcam --calib camera.json       # a calibration file (best)
facetrack-webcam --persons                 # add the body detector -> body-height cue + feet for method 2
facetrack-webcam --persons --cam-height 1.1 --cam-tilt 10   # camera on a tripod: enables method 2
facetrack-webcam --persons --mavlink udp:127.0.0.1:14550    # live height/attitude from a drone or ArduPilot SITL
facetrack-webcam --mode group              # aim at the middle of everyone
facetrack-webcam --gestures                 # control it with your hands, see below (needs mediapipe, see docs/ROS2.md)
facetrack-webcam --mode follow --follow-distance 5 --follow-speed 0.3   # follow one person, slowly
facetrack-webcam --json --headless         # just print results (pipe into anything)
facetrack-webcam --source clip.mp4 --save out.mp4
facetrack-webcam --source photo.jpg --save out.jpg
```

### Flight modes

| Mode | Who it tracks | How the drone moves | Hand gestures |
|---|---|---|---|
| `follow` | the **first person it sees**, and nobody else. If they leave, it waits for them; it recognises them again **by their face**, or by the colours of their clothes when the face is too small or turned away | turns, goes up/down, and moves **slowly** forward/back to keep `--follow-distance` (default 4 m, top speed 0.5 m/s). When the person is lost it **turns on the spot** toward where they were last seen until it finds them | **fist** only |
| `tripod` (default) | one person, whoever is there (keeps the same one while visible) | turns and goes up/down only, never forward/back | **point**: your fingertip counts like a second person, so the camera centres the box around you *and* your finger. A finger with no person = no tracking. Plus all the held gestures below |
| `group` | everyone: centres the box around all faces | turns and goes up/down only | all the held gestures below |

Hold a gesture for about 0.6 s and it happens once; change your hand before doing it again.

| Gesture | What it does | Works in |
|---|---|---|
| **fist**, held up | with one person in view, switches to tripod mode; with two or more, to group mode. Either way the drone stops moving forward and back, but keeps turning and going up/down | every mode |
| **thumbs up** | follows the person who shows it | tripod, group |
| **two fingers** (victory sign) | starts a video, and stops it the next time (a running video keeps going when the mode changes) | tripod, group |
| **open palm** | takes a photo | tripod, group |

One person's fist is enough for a group, and somebody who appears for less than half a second isn't counted. Thumbs up follows whoever shows it. Close to the camera anyone's fist counts; past about 1.5 m follow mode only sees the hands of the person it follows. The fist is not an emergency stop: the drone still turns and climbs in tripod and group mode, and the hand model can miss it, so keep the RC switch at hand.

Switch instantly with keys **1** (follow), **2** (tripod), **3** (group) in the window (a bar at the top shows the active mode), `--mode follow|tripod|group` at start, `MODE FOLLOW` on the ESP32's USB serial, or `ros2 topic pub --once /facetrack/set_mode std_msgs/msg/String "{data: follow}"` in ROS 2. **R** (or `RESET`, or `/facetrack/reset_lock`) makes follow mode forget its person and lock onto the next one. Follow mode is meant to run on a Raspberry Pi on the drone: see [docs/RASPBERRY_PI.md](docs/RASPBERRY_PI.md).

### Where it runs

It works with any camera because everything is computed from a camera model that you can build from whatever specs you have. The same core runs in four places:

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

The core in `facetrack/` (`camera`, `geometry`, `tracker`, `pipeline`, `control`, `sscma`, `types`) is pure Python with no dependencies: no camera, window or serial I/O.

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

* **Checkerboard (accurate):** `facetrack-calibrate --source 0 --square-mm 24 -o camera.json`. Show a printed 9×6-inner-corner board from ~15 angles, pressing SPACE for each, then C.
* **Ten-second self-calibration:** `facetrack-webcam --known-distance 1.0`, stand exactly 1 m from the camera facing it, press `k`, then `s` to save. This also absorbs your detector's box size.

### Output (one JSON line per frame with `--json`)

```json
{"t": 3.21, "n": 2, "mode": "tripod", "target": "face:1", "yaw_deg": -4.1, "pitch_deg": 7.8,
 "direction": "left 4.1°, up 7.8°",
 "distance_m": 6.02, "method1_size_m": 6.3, "method2_ground_m": 5.9,
 "faces": [{"id": 1, "center": [512.0, 233.0], "offset_px": [-128.0, -127.0],
            "yaw_deg": -4.1, "pitch_deg": 7.8,
            "distance_m": 6.02, "method1_size_m": 6.3, "method2_ground_m": 5.9,
            "rangefinder_m": null, "ground_distance_m": 5.4,
            "cues": {"ipd": 6.1, "face_width": 6.5, "face_height": 6.4, "body_height": 6.2, "ground_plane": 5.9},
            "guessed": false}, ...],
 "group": {"count": 2, "yaw_deg": 1.2, "pitch_deg": 6.9, "distance_m": 2.10},
 "cmd": {"valid": true, "yaw_rate_dps": -3.2, "pitch_rate_dps": 0.0, "forward_mps": 0.0,
         "climb_mps": 0.17, "searching": false}}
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

Any detector works: produce `Detection`s (label `"face"` or `"person"`, optional landmarks `left_eye`, `right_eye`, `nose`, `left_ear`, `right_ear`).

### Grove Vision AI V2 + ESP32 (the drone side)

See **[docs/EMBEDDED.md](docs/EMBEDDED.md)** for wiring, which models to flash, the firmware, calibration, and MAVLink. In short: the Himax chip runs the neural network, and the XIAO ESP32S3 reads boxes over I2C, runs `aimcore.h` (a C++ port of this core, tested against the Python version), and sends yaw-rate, gimbal-pitch and optional forward-speed commands to an ArduPilot flight controller.

You can test the module on the laptop first by plugging it in by USB:

```bash
pip install -e ".[laptop,grove]"
facetrack-grove --port /dev/ttyACM0 --model face --image     # COMx on Windows
```

### ROS 2

`ros2/facetrack_ros` is a ROS 2 package with a webcam node, the facetrack node (webcam, image topic or Grove-over-USB input) and a launch file. It has been built and tested on ROS 2 Lyrical / Ubuntu 26.04. **Step-by-step guide: [docs/ROS2.md](docs/ROS2.md).**

```bash
cd ~/ros2_ws/src && git clone https://github.com/duckpop/facetrack.git && cd .. && colcon build --symlink-install
source install/setup.bash && ros2 launch facetrack_ros facetrack.launch.py
```

## Built with

Python, OpenCV, NumPy, C++ on the ESP32 (Arduino), Grove Vision AI V2 (SSCMA), MAVLink, ArduPilot, ROS 2, MediaPipe
