# Running facetrack in ROS 2 (Ubuntu 26.04 + ROS 2 Lyrical)

These steps were tested in a clean `ros:lyrical-ros-base` (Ubuntu 26.04) container with a looping video, a still
image topic, and a simulated Grove Vision AI V2. They have not been tested with a real webcam or a real module yet.
On Ubuntu 24.04, use `jazzy` everywhere `lyrical` appears below.

## 0. Check that ROS 2 works

```bash
source /opt/ros/lyrical/setup.bash
echo $ROS_DISTRO          # should print: lyrical
ros2 doctor               # should end with "All N checks passed" (a few warnings are fine)
```

Add the `source` line to `~/.bashrc` so every new terminal has it:

```bash
echo "source /opt/ros/lyrical/setup.bash" >> ~/.bashrc
```

## 1. Install what the node needs (once)

```bash
sudo apt update
sudo apt install -y git python3-colcon-common-extensions python3-opencv opencv-data python3-serial \
                    ros-lyrical-rqt-image-view
sudo usermod -aG video,dialout $USER     # webcam + USB serial access, then log out and back in
```

## 2. Get the code and build it (once, and again after every `git pull`)

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/duckpop/facetrack.git
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 run facetrack_ros download_models    # YuNet face detector (~230 kB), SFace face recognition (~37 MB), gestures (~8 MB)
```

Each new terminal needs `source ~/ros2_ws/install/setup.bash` (or add it to `~/.bashrc` too).

## 3. Run it

**Laptop webcam.** The camera is read inside the facetrack node, so only the newest frame is processed, and a live window opens:

```bash
ros2 launch facetrack_ros facetrack.launch.py
```

The node logs `processing N fps, detector M ms/frame` every 5 s. Use `show_window:=false` to turn the window off.
Use `input:=camera_node` to run the webcam as a separate node that publishes `/camera/image_raw` for other nodes.

Useful options (add any of them to the line above):

| Option | What it does |
|---|---|
| `dfov_deg:=78` / `hfov_deg:=62` | your camera's field of view (from its spec sheet) |
| `right_device:=2 stereo:=/path/stereo.json` | a second camera on the right, for real distance: see [STEREO.md](STEREO.md) |
| `calib:=/path/camera.json` | a checkerboard calibration (`facetrack-calibrate`, see README), the most accurate option |
| `device:=1` or `device:=/dev/video2` | a different camera, or `device:=clip.mp4` to test on a video (it loops) |
| `persons:=true` | also detect bodies: adds the body-height cue and lets method 2 see the feet (**much** slower, a few fps) |
| `detect_width:=480` | run the detector on a smaller copy of the frame (default 640): faster, but finds fewer far-away faces |
| `cam_height_m:=1.1 cam_tilt_deg:=10` | camera height and tilt, which turns on **method 2** (ground plane) |
| `mode:=follow` / `mode:=tripod` / `mode:=group` | the flight mode (see the README's "Flight modes"; default tripod). Press **1** / **2** / **3** in the live window to switch instantly (the top bar shows the active mode), **R** to make follow mode pick a new person |
| `follow_distance_m:=5 follow_speed_mps:=0.3` | follow mode: distance to keep and top speed |
| `search_yaw_dps:=15` | follow mode: how fast to turn while looking for a lost person (0 = don't turn) |
| `vertical:=gimbal` | send up/down error to a gimbal (`angular.y`) instead of climbing (`linear.z`, default) |
| `width:=640 height:=480` | lower camera resolution: many webcams only do 30 fps at 640×480 (check with `v4l2-ctl --list-formats-ext`) |
| `fourcc:=MJPG` or `fourcc:=YUYV` | force the webcam's pixel format |

**Grove Vision AI V2 over USB** (the detector runs on the module, so no image is needed):

```bash
ros2 launch facetrack_ros facetrack.launch.py input:=grove grove_port:=/dev/ttyACM0 grove_model:=face grove_size:=240x240
```

Use `ls /dev/ttyACM*` to find the port. `grove_model` is `face`, `person`, `pose` or `coco`, matching the model you flashed.

**Any other ROS camera** (e.g. `usb_cam` or `v4l2_camera`, which already publish calibrated `camera_info`):

```bash
ros2 launch facetrack_ros facetrack.launch.py input:=topic image:=/image_raw camera_info:=/camera_info
```

## 4. See the output

In a second terminal (after `source ~/ros2_ws/install/setup.bash`):

```bash
ros2 topic echo /facetrack/distance     # x = best distance, y = method 1 (size), z = method 2 (ground), metres
ros2 topic echo /facetrack/aim          # x = yaw deg (+ right), y = pitch deg (+ up), z = distance m
ros2 topic echo /facetrack/result --field data    # full JSON, same as the laptop app
ros2 run rqt_image_view rqt_image_view /facetrack/debug_image   # half-size video with boxes, angles, distances
```

A value of `.nan` means "not available". For example, method 2 shows `.nan` until you give a camera height.

| Topic | Type | Content |
|---|---|---|
| `/facetrack/result` | `std_msgs/String` | full JSON per frame: every face, all cues, group, command |
| `/facetrack/distance` | `geometry_msgs/Vector3Stamped` | x best, y method 1 (body size), z method 2 (ground plane) |
| `/facetrack/aim` | `geometry_msgs/Vector3Stamped` | x yaw deg, y pitch deg, z distance |
| `/facetrack/cmd` | `geometry_msgs/Twist` | `angular.z` yaw rate rad/s (+ = left, ROS convention), `linear.z` climb m/s (+ = up), `linear.x` forward m/s (follow mode only), `angular.y` gimbal pitch rate (only with `vertical:=gimbal`) |
| `/facetrack/debug_image` | `sensor_msgs/Image` | annotated frame (not with the Grove) |
| `/camera/image_raw`, `/camera/camera_info` | | from the webcam node; `camera_info` holds the intrinsics built from your specs |
| `/facetrack/finger` | `geometry_msgs/Vector3Stamped` | your fingertip (tripod + gestures): x yaw deg, y pitch deg |
| `/facetrack/photo` | `std_msgs/String` | path of each photo taken with an open palm |

Record a test run with `ros2 bag record /facetrack/result /facetrack/distance /facetrack/aim`.

## Hand gestures

Install once (the `--no-deps` matters: mediapipe would otherwise pull in a second OpenCV that breaks the apt one):

```bash
sudo apt install libegl1 libgles2 python3-matplotlib
pip install --user --break-system-packages --no-deps mediapipe absl-py certifi "flatbuffers~=25.9" sounddevice
ros2 run facetrack_ros download_models      # also fetches the 8 MB gesture model
```

Gestures are on by default when mediapipe is installed (the node logs `hand gestures on`, or why they are off).
Which ones work depends on the mode:

* **tripod, point** with your index finger: a yellow dot sits on your fingertip, and the fingertip counts like a
  second person. The camera centres the yellow box around you **and** your finger (`"target": "face:1+finger"`).
  A finger with nobody in view does nothing. The fingertip direction is on `/facetrack/finger`.
* **every mode, fist** held up for about 0.6 s: switches to tripod with one person in view, or to group with two or
  more. The drone stops moving forward and back, but keeps turning and climbing.
* **tripod and group, thumbs up**: switches to follow, locked onto the person who showed it.
* **tripod and group, two fingers**: starts a video, and stops it the next time. The plain
  camera picture is saved to `~/facetrack_photos/video_<date>_<time>.mp4`.
* **tripod and group, open palm** held still for about 0.6 s (a bar fills up) takes a photo: the screen flashes and
  the plain camera frame (no boxes) is saved to `~/facetrack_photos/photo_<date>_<time>.jpg` and published on
  `/facetrack/photo`. Lower your hand before the next photo; there's a 3 s gap between photos.
* **follow**: only the fist, so nothing else you do with your hands disturbs it.
* Hands are looked for in the whole picture and close around each person in turn, because a hand further
  than about 1.5 m is too small for the model in the whole picture.
* Turn off with `gestures:=false`; change the folder with `photo_dir:=/some/dir`. Gestures cost about 20–25 ms a frame.

## Changing mode while it runs

```bash
ros2 topic pub --once /facetrack/set_mode std_msgs/msg/String "{data: follow}"
ros2 topic pub --once /facetrack/reset_lock std_msgs/msg/Empty "{}"     # follow: pick a new person
```

## 5. Method 2 from a real drone (MAVROS)

If the drone's flight controller is connected through MAVROS, facetrack reads height and attitude from
`/mavros/local_position/pose` automatically. Add `mount_tilt_deg:=` with the camera angle below the nose.
If you have a downward rangefinder, remap its `sensor_msgs/Range` topic to `altitude_range` for true height above the ground.
A forward rangefinder remapped to `forward_range` becomes the rangefinder cue. Live data overrides `cam_height_m`/`cam_tilt_deg`,
and anything older than 1 s is ignored.

`/facetrack/cmd` is **not** connected to anything that moves the drone. Wiring it to MAVROS setpoints is a deliberate
next step, and should be done in SITL first (see LIMITATIONS.md).
