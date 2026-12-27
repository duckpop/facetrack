# Limitations: read before trusting the numbers (or flying)

## Distance is an estimate, not a measurement

A single camera can't measure depth ([two cameras](STEREO.md) can). With one camera, every method assumes a body part has an *average* size:

* **People differ.** Adult inter-pupillary distance ranges from about 54 to 74 mm, and face widths vary similarly. A child
  can read as 30–50 % farther away than they are. Expect **±10–25 %** per method even when everything else is perfect.
* **Head turn.** The eye spacing and face width shrink as the head turns (cos of the yaw angle), so a person in profile
  reads as *farther*. Nothing corrects for this yet.
* **Detector box size.** `face_width` and `face_height` depend on how tight a particular detector draws its boxes. Tune
  `face_width_m` once per detector (`k` self-calibration does this for you).
* **Body height** needs the whole body in frame. Clipped boxes are skipped, and sitting, crouching or partly
  hidden people read as farther away.
* **Resolution.** On the Grove module, a face 4 m away is only a few pixels wide at 192×192, so one pixel of
  box error can mean ±20 % or more. Distances beyond about 3–5 m (face model) are rough.
* The two methods are not fully independent: both scale with the focal length, so a wrong FOV biases both
  the same way. **Calibrate.**

### Method 2 (ground plane) has different weaknesses, which is the point

* It assumes **flat ground** between the drone and the person. Slopes, stairs, or a person on a roof or a hill break it.
* Height above **takeoff** (barometer/GPS) drifts by 0.5–2 m. A downward rangefinder fixes that.
* The camera tilt must be right: the airframe attitude plus the mount angle, or the gimbal attitude. A 1° error matters a lot at shallow angles.
  When the drone is low and the person is far away, the error grows fast (the reported sigma shows this). It works best looking down at 15° or more.
* It needs the **feet** in view (a body or pose model). The face fallback assumes a standing person whose face is 1.6 m above the ground.
* Video and attitude data aren't time-synchronised. During fast manoeuvres, the attitude may be from slightly before or after the frame.

When methods 1 and 2 disagree a lot, one of the assumptions above is broken. Log both and compare them.

For true ranging, add a forward rangefinder (ToF/LiDAR, used automatically as the `rangefinder` cue) or [use two cameras](STEREO.md), and read there what throws them off: a camera that has turned slightly, and pictures not taken at the same moment.

## Angles

* Angles are exact *given correct intrinsics*. A wrong FOV scales every angle: a 10 % FOV error gives about a 10 % angle error.
* The default lens model is pinhole plus OpenCV radial/tangential distortion. Fisheye lenses (e.g. the 160° OV5647)
  need a calibration with distortion, and even then the edges are approximate.
* The angles are relative to the **camera**. If the camera is tilted on the airframe, or the drone is pitching while
  it flies forward, the flight controller's attitude has to be added for world-frame aiming. That isn't done here.
* On the Grove module the exact crop/resize from the sensor to the model input isn't documented. The firmware assumes a centre
  crop. Check it with the checkerboard procedure in EMBEDDED.md.

## Detection and tracking

* "Group" aiming uses the middle of the box around all faces. With one person near and one far, it aims between them.
* **Follow mode recognises its person by face** (OpenCV's SFace), and by clothes colour only when the face can't be
  judged: under about 21 pixels wide, in profile, or without the YuNet and SFace models. In those cases two people in
  similar clothes can still be confused until the face is clear enough to check. Close relatives, masks, sunglasses,
  motion blur and backlight make faces harder to tell apart. It is not a security check: a photo of you passes.
  The face is learned at the start of each lock, kept in memory only and forgotten on R, a mode change or exit.
  The Grove over USB uses clothes colour (with `--image`). On the ESP32 (no image) it can't see faces or clothes: after a loss it only takes someone back when exactly one person is in view.
* **Follow mode searches forever** by turning on the spot while the person is lost. Set `search_yaw_dps` to 0
  to make it just hover, and keep a hand on the RC switch.
* Follow mode keeps distance with the distance *estimate* (methods 1 + 2), which is roughly ±10–25 %, unless two cameras measure it.
* The fingertip target is a 2D image point: it's centred with you, it is not a 3D "look where I point".
* **The fist is not an emergency stop.** It switches to tripod or group mode, where the drone still turns and climbs. The hand model can miss it (bad light, motion blur, a hand outside the
  picture or, beyond about 1.5 m, more than about 60 cm from your face). Use the RC mode switch when it matters.
  Gesture range was only checked with hand photos shrunk to the size they'd have at 2 to 6 m, not with a live camera.
* Gestures run on the laptop / ROS 2 only. The Grove Vision AI V2 runs one model at a time and has no hand-landmark
  model, so the finger target can't run there. An open-palm photo is possible on the Grove in principle (SenseCraft's
  rock-paper-scissors model, "paper" = open palm, plus `AT+ACTION` with `save_jpeg()` to its TF card), but it
  replaces the face model while it runs and isn't implemented.
* The tracker matches by box overlap and position. Two people crossing can swap IDs (follow mode checks the face every second and lets go if it has become somebody else's).
* `MODEL_PERSON` and body-only detections **guess** the head position from the body box (`"guessed": true` in the JSON).
* YuNet and Haar miss faces in profile, at steep angles, in backlight or with masks. Haar and the HOG body detector
  are older and produce more false positives, and OpenCV 5 removed them (hence the `opencv-python<5` pin).
* Webcam latency (50–150 ms) and Grove inference time add lag. With high gains, the controller will oscillate.

## What has and hasn't been tested

Tested during development ([56 tests, kept in the git history](https://github.com/duckpop/facetrack/tree/38861c2/tests)):

* Camera model maths: the FOV, sensor and pixel-pitch builders, crop/scale, and distortion inversion.
* Angle and distance maths, using synthetic faces with known 3D positions (methods recover the truth within 2 %).
* Pipeline behaviour: two-method distances, group box, the three flight modes (follow lock + re-acquire by clothes + search, tripod finger target, group), the slow-follow ramp, head guessed from a body box, pose keypoints.
* Follow mode's face recognition with YuNet, on simulated scenes made from still photos of public figures (LFW dataset),
  not on live video or a Pi. Someone else in identical clothes was followed in 1 of 48 runs (48 of 48 with clothes colour alone).
* SSCMA JSON parsing. The format comes from Seeed's protocol doc and driver source, not from a live module.
* The C++ firmware core against Python (same numbers), and the whole sketch running on a PC with a fake
  Grove module, including MAVLink messages decoded with pymavlink.
* Method 2 against synthetic scenes with known height, tilt and roll (within 1 %), and the ESP32 sketch reading
  ATTITUDE and altitude from a fake flight controller.
* Checkerboard calibration on synthetic images (recovered fx = 600.5 against a true value of 600).
* The webcam app running on a still photo with the Haar detector.

**Not tested here:**

* A live webcam, the real Grove Vision AI V2,
  compiling with the ESP32 toolchain, the `--mavlink` laptop link against SITL or a real FC, the ROS 2 node with a real webcam or MAVROS (it was built and run on ROS 2 Lyrical with a video file, image topic and a simulated Grove), and any flight. Expect small fixes on first contact with hardware.

## Flying safely

1. Props **off**. Watch the USB JSON and the MAVLink messages in Mission Planner/QGC (MAVLink Inspector).
2. Run SITL (ArduPilot software-in-the-loop) with the ESP32 or the laptop app feeding commands.
3. First real flights: low `MAX_YAW_RATE_DPS`, `DEFAULT_MODE MODE_TRIPOD` (no forward/back), open area, with a pilot
   ready to switch out of GUIDED. The FC ignores these commands in any other mode, which makes switching modes your kill switch.
4. Never point a forward-moving distance hold at people without a safety pilot. Check your local drone rules
   about flying near people and about recording identifiable faces.
