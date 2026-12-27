# Two cameras: real distance

With one camera, facetrack estimates distance from how big people usually are. With two cameras side by side it
**measures** it: the same face lands in a slightly different place in each picture, and that shift gives the distance
by triangulation. How tall or wide the person is no longer matters.

```
distance = focal length (pixels) × gap between the cameras / shift (pixels)
```

At 1280×720 with a 78° (diagonal) lens and a 20 cm gap, someone 4 m away is shifted by about 45 pixels.

**Tested only on computer-made camera pairs so far, not on real cameras or a Raspberry Pi.** See
[what was tested](#what-was-tested).

## 1. The cameras

* **Two of the same camera, same settings.** Fixed focus is best. Autofocus changes the lens and undoes the calibration.
* **Mount both on one stiff bar, about 20 cm apart (lens to lens), pointing the same way.** If one turns by 0.3° left or
  right, which you can't see by eye, distances at 2 to 6 m are off by about 9%. Tape and soft plastic are not enough.
* **They should take their pictures at the same moment.** If one is 16 ms late (half a frame, normal for two separate
  USB webcams), a person walking sideways at 1 m/s, or a drone turning at 20°/s, makes the distance about 9% wrong.
  Standing still it makes no difference. So USB webcams are fine for trying it on a desk. For flying use cameras that are
  synchronised: two Raspberry Pi camera modules on a Pi 5, or a USB stereo camera pair with a shared trigger that shows
  up as two cameras.
* facetrack pairs the pictures that are closest in time and warns if they are more than 5 ms apart.

"Left" and "right" are as seen from **behind** the cameras, looking where they look.

## 2. Calibrate (once, and again whenever a camera has moved)

Print a checkerboard with 9×6 inner corners, glue it to something flat, and measure one square.

```bash
facetrack-calibrate --source 0 --right-source 1 --square-mm 24 -o stereo.json
```

Hold the board so that **both** pictures show it whole. Press SPACE for about 15 to 20 different positions and tilts,
including the corners of the picture, then C. Hold it still for each one.

Check the two numbers it prints:

* **RMS** should be under 0.4 px. In testing, 0.06 px gave 0.5% error and 0.9 px gave 5% (13% at worst).
* **The gap between the cameras** should match your ruler. If it doesn't, `--square-mm` is wrong.

Without a screen, save pictures in pairs and use `--images "left/*.jpg" --right-images "right/*.jpg"`.

Then stand at a distance you have measured with a tape, for example 4 m, and compare. Do this before every flying day:
it is the only way to notice that a camera has turned a little to the left or right. (If one has tilted up or down,
facetrack notices and warns.)

## 3. Run

```bash
facetrack-webcam --source 0 --right-source 1 --stereo stereo.json                 # two USB cameras
facetrack-webcam --source picam0 --right-source picam1 --stereo stereo.json       # two Pi cameras on a Pi 5
ros2 launch facetrack_ros facetrack.launch.py device:=0 right_device:=2 stereo:=/path/stereo.json   # ROS 2
```

On Linux one webcam often takes two numbers, so the second camera may be 2 (`v4l2-ctl --list-devices`). Use the
size you calibrated at, or one with the same shape. For Pi cameras, facetrack locks the focus at 4 m and asks the
system to synchronise the two, in both the calibration and the app.

Hand signs work here too and are on by default (`--gestures off` turns them off). They use the left camera.

## What you get

`distance_m` is the two-camera distance whenever it can be measured, and follow mode keeps its distance with it.
`method3_stereo_m` holds the same measurement. The one-camera estimates are still reported (`method1_size_m`,
`method2_ground_m`) but no longer mixed in.

**If `method3_stereo_m` is `null`, `distance_m` is the old one-camera estimate.** That happens when:

* the right camera can't see the person (hidden behind something, or at the edge of the picture)
* the face is under about 12 pixels wide (further than about 10 m at 1280×720, 6 to 8 m at 640×480)
* the match isn't clear enough. No measurement is better than a wrong one.

Gaps of up to 5 frames keep the last measurement.

Faces are detected in the left picture only, so the second camera costs little: 1 to 3 ms per person on a PC. Yaw and
pitch are measured from the **left** camera, so mount that one in the middle of the drone if you can. With `--persons`,
someone facing away is measured on their upper body.

This needs both pictures, so it doesn't work on the Grove or the ESP32, or with ROS image topics (`input:=topic`).

## What was tested

Rendered 1280×720 pairs with real face photos on 3D heads, lens distortion, cameras pointing slightly different ways,
noise and different brightness, found by the real YuNet face detector:

| Test | Error of two cameras | Error of one camera (body size) |
|---|---|---|
| 0.6 to 1 m | about 1%, 2.4% at worst | 8%, 26% at worst |
| 2 to 8 m | about 0.4%, 1.0% at worst | 6%, 18% at worst |
| Whole chain: calibrate with 18 checkerboard pictures, then a person walking from 1.5 to 6 m | 0.5%, 1.6% at worst | 4.5%, 9.6% at worst |

Five people in a row, five identical faces in a row, and people hidden from the right camera: of 300 faces, 275 were measured, none wrong
(over 5% off), and the 25 hidden ones were correctly left out. Real cameras will do worse than this, because of calibration, timing and motion blur.
