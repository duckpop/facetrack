# Fly it in a simulator

![Left: the Gazebo window, with the drone in front of two walking people. Right: what the drone's camera sees, in group mode, with a box around both faces.](images/simulator.jpg)

[Gazebo](https://gazebosim.org) simulates a drone with a camera and two people who walk around. facetrack looks at the
drone's camera and flies the drone, and **your own hands at the webcam** switch the mode. Nothing real moves.

The drone is flown by Gazebo's own velocity controller, not by ArduPilot or another flight controller, so this tests
what facetrack sees and decides, not the messages it would send to a real flight controller.

## Install (once)

First get facetrack running in ROS 2: steps 0 to 2 and "Hand gestures" in [ROS2.md](ROS2.md). Then:

```bash
sudo apt install ros-lyrical-ros-gz
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

## Run

```bash
ros2 launch facetrack_sim sim.launch.py
```

Three windows open: Gazebo, the drone's camera, and your webcam. The drone takes off by itself as soon as it sees
somebody, because it climbs to the height of their face. Then hold a sign for about 0.6 s, within 1.5 m of the webcam:

| Your sign | What the simulated drone does |
|---|---|
| **thumbs up** | follows the person it is tracking (in group mode: the nearest one) |
| **fist** | tripod mode if its camera sees one person, group mode if it sees more |
| **two fingers** | starts or stops a video from the drone's camera |
| **open palm** | takes a photo with the drone's camera |

Pointing does nothing here: your fingertip isn't in the drone's picture. As on the real drone, follow mode only
listens to the fist. Keys **1**, **2**, **3** and **R** work in the drone's camera window too.

| Option | What it does |
|---|---|
| `hands:=false` | don't use the webcam; switch modes with the keys |
| `mode:=follow` | start in another mode |
| `device:=1` | another webcam |
| `gui:=false` | no windows (watch `/facetrack/debug_image` instead) |

## What to look for

The two people repeat the same 100 seconds:

* **0–75 s** the person in green steps back, goes to their right (your left) and comes closer. In follow mode the drone
  should stay about 4 m away.
* **75–90 s** they run off to the right and stay out of the picture. The drone should turn to look for them, and **not**
  follow the person in red when it finds that one first.
* **90–100 s** they come back. The drone should recognise the green sweater once it has turned round to them, which can
  take until the next round starts.

The two people have the same face, so face recognition is switched off here and follow mode goes by clothes. They also
walk backwards sometimes, so that their faces stay in view.

## Change it

* **The people's routes**: the `<waypoint>` lines in `ros2/facetrack_sim/worlds/people.sdf`.
* **More sensors on the drone**: add a `<sensor>` in `ros2/facetrack_sim/models/drone/model.sdf` (the place is marked),
  and its topic to the bridge in `ros2/facetrack_sim/launch/sim.launch.py`.

## If something is wrong

* **It is slow or jerky**: Gazebo needs a graphics card for full speed. The percentage at the bottom right of its window is
  the speed compared with real time. Try `gui:=false`.
* **The hand window doesn't open**: the terminal says why. Usually mediapipe or the models are missing (see ROS2.md),
  or another program is using the webcam.
* **"Unable to find" a model**: run `source ~/ros2_ws/install/setup.bash` in that terminal.
