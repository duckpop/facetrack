# Limitations: read before trusting the numbers (or flying)

## Distance is an estimate, not a measurement

A single camera can't measure depth. Every method assumes a body part has an *average* size:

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

For real ranging, add a rangefinder (ToF/LiDAR) or use stereo.

## Angles

* Angles are exact *given correct intrinsics*. A wrong FOV scales every angle: a 10 % FOV error gives about a 10 % angle error.
* The default lens model is pinhole plus OpenCV radial/tangential distortion. Fisheye lenses (e.g. the 160° OV5647)
  need a calibration with distortion, and even then the edges are approximate.
* The angles are relative to the **camera**. If the camera is tilted on the airframe, or the drone is pitching while
  it flies forward, the flight controller's attitude has to be added for world-frame aiming. That isn't done here.
* On the Grove module the exact crop/resize from the sensor to the model input isn't documented. The firmware assumes a centre
  crop. Check it with the checkerboard procedure in EMBEDDED.md.

## Detection and tracking

* "Group" aiming uses the plain centroid of face centres. With one person near and one far, it aims between them.
* The sticky tracker matches by box overlap and position only (no appearance features). Two people crossing can swap IDs.
* `MODEL_PERSON` and body-only detections **guess** the head position from the body box (`"guessed": true` in the JSON).
* YuNet and Haar miss faces in profile, at steep angles, in backlight or with masks. Haar and the HOG body detector
  are older and produce more false positives, and OpenCV 5 removed them (hence the `opencv-python<5` pin).
* Webcam latency (50–150 ms) and Grove inference time add lag. With high gains, the controller will oscillate.

## What has and hasn't been tested

Tested (`pytest`, 30 tests):

* Camera model maths: the FOV, sensor and pixel-pitch builders, crop/scale, and distortion inversion.
* Angle and distance maths, using synthetic faces with known 3D positions (methods recover the truth within 2 %).
* Pipeline behaviour: two-method distances, group centroid, sticky lock, head guessed from a body box, pose keypoints.
* SSCMA JSON parsing. The format comes from Seeed's protocol doc and driver source, not from a live module.
* The C++ firmware core against Python (same numbers), and the whole sketch running on a PC with a fake
  Grove module, including MAVLink messages decoded with pymavlink.
* Checkerboard calibration on synthetic images (recovered fx = 600.5 against a true value of 600).
* The webcam app running on a still photo with the Haar detector.

**Not tested here:**

* A live webcam, the YuNet model (it couldn't be downloaded in the build environment), the real Grove Vision AI V2,
  compiling with the ESP32 toolchain, the ROS 2 node inside a ROS install, and any flight. Expect small fixes on first contact with hardware.

## Flying safely

1. Props **off**. Watch the USB JSON and the MAVLink messages in Mission Planner/QGC (MAVLink Inspector).
2. Run SITL (ArduPilot software-in-the-loop) with the ESP32 or the laptop app feeding commands.
3. First real flights: low `MAX_YAW_RATE_DPS`, `HOLD_DISTANCE_M = NAN` (yaw only), open area, with a pilot
   ready to switch out of GUIDED. The FC ignores these commands in any other mode, which makes switching modes your kill switch.
4. Never point a forward-moving distance hold at people without a safety pilot. Check your local drone rules
   about flying near people and about recording identifiable faces.
