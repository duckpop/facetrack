# Grove Vision AI V2 + XIAO ESP32S3 on the drone

## What the hardware can actually do

* **Grove Vision AI V2** has a Himax WiseEye2 HX6538 (Cortex-M55 plus an Ethos-U55 NPU) and a CSI camera
  (the kit ships an OV5647 sold as "62° FOV"). It runs **SSCMA** firmware. You flash a model to it from
  [SenseCraft AI](https://sensecraft.seeed.cc) in the browser.
* It reports **results, not video** (JPEG previews are optional and slow). Results are boxes
  `[x_center, y_center, w, h, score 0-100, class]`, and for pose models also keypoints, **in pixels of
  the model's input image** (e.g. 192×192 or 240×240), not the sensor's native resolution.
  Source: SSCMA AT protocol and the `Seeed_Arduino_SSCMA` driver (`boxes_t`, `keypoints_t`).
* The ESP32 talks to it with the `Seeed_Arduino_SSCMA` library over **I2C at address 0x62**
  (UART and SPI also work). The XIAO ESP32S3 plugs straight onto the module's header.
* SenseCraft's library includes person detection, face detection and YOLOv8 pose models for this
  board. The exact list and input sizes change, so check the model card. Himax's own (non-SSCMA)
  firmware also has a face detection + face mesh pipeline, but this project doesn't use it.
* Expect roughly **10–30 inferences per second** depending on the model. The `perf_ms` field in the output shows yours.

## Which model to flash

| `MODEL_KIND` in `config.h` | Model on SenseCraft | Face centre | Distance methods |
|---|---|---|---|
| `MODEL_FACE` (default) | a face detection model | the face box | method 1: `face_width` + `face_height`; method 2: face fallback only |
| `MODEL_POSE` | a YOLOv8 pose model (COCO 17 keypoints) | eyes/nose keypoints | method 1: `ipd` + `body_height`; method 2: feet |
| `MODEL_PERSON` | person detection | **guessed** from the top of the body box | method 1: `body_height`; method 2: feet |

`MODEL_POSE` gives the best distances (eye spacing does not depend on how tight a detector draws its boxes).
`MODEL_FACE` aims most precisely at close range. `MODEL_PERSON` works furthest away, but the face position is only a guess.

## Wiring

```
Grove Vision AI V2  ── XIAO ESP32S3 plugged on the back header (I2C SDA/SCL + 5V/GND)
XIAO D6 (GPIO43, TX) ──► flight controller TELEM RX
XIAO D7 (GPIO44, RX) ◄── flight controller TELEM TX
GND ─────────────────── flight controller GND
```

On ArduPilot, set the TELEM port to MAVLink2 at 57600 (e.g. `SERIAL2_PROTOCOL=2`, `SERIAL2_BAUD=57`).

## Firmware

`firmware/esp32_face_aim/`

* `config.h`: camera, model, gains, output. **This is the only file you need to edit.**
* `aimcore.h`: the C++ core (camera model, angles, distances, tracker, controller), with no heap and no Arduino dependencies.
* `esp32_face_aim.ino`: reads the Grove module, runs the core, prints JSON, and optionally sends MAVLink.

Arduino IDE: install the esp32 board package, pick **XIAO_ESP32S3**, install the libraries
**Seeed_Arduino_SSCMA**, and **MAVLink** if you set `USE_MAVLINK 1`. Then open the sketch and upload.
Open the Serial Monitor at 115200. You'll see one JSON line per frame, in the same format as the laptop app.

USB serial commands: `INFO` (print intrinsics), `CAL 1.5` (stand 1.5 m away facing the camera
to set the focal length), `MODE FOLLOW`, `MODE TRIPOD`, `MODE GROUP`, `RESET`.

### Getting the camera numbers right

The module crops and resizes the sensor image to the model input, so intrinsics must be in **model input
pixels**. `config.h` takes the sensor frame size and lens FOV, and `Camera::forModelInput()` assumes a
centre crop to the model's aspect ratio. Seeed doesn't document the exact crop/resize, so check it once:

1. Plug the module into the laptop: `facetrack-grove --port … --image --save-frames frames/`
   while you move a printed checkerboard around.
2. `facetrack-calibrate --images "frames/*.jpg" --square-mm 24 -o grove_cam.json`
3. Copy `fx, fy, cx, cy` into `config.h` and set `CAM_USE_CALIB 1`. If the preview JPEG size differs
   from `MODEL_W×MODEL_H`, scale the numbers by the ratio.

Or use `CAL <metres>` on the ESP32. It's quick and it absorbs the detector's box size, but it only gives the focal length.

## Method 2 (ground plane) on the drone

With `USE_MAVLINK 1` the sketch asks the flight controller (`MAV_CMD_SET_MESSAGE_INTERVAL`) to send these, and reads them:

* `ATTITUDE`: airframe pitch and roll. Camera tilt = `MOUNT_TILT_DOWN_DEG` minus nose-up pitch.
* `GLOBAL_POSITION_INT.relative_alt`: height above the takeoff point.
* `DISTANCE_SENSOR`: a **downward** rangefinder (orientation 25) overrides altitude with true height above ground.
  A **forward** one (orientation 0) becomes the optional `rangefinder` cue.
* `GIMBAL_DEVICE_ATTITUDE_STATUS`: with `CAM_ON_GIMBAL 1`, the gimbal's earth-frame pitch is used instead.

Data older than 1 s is ignored. Without live data, it uses `CAM_HEIGHT_M` / `CAM_TILT_DOWN_DEG` from `config.h`.
Leave those at `NAN` to switch method 2 off. A body detector (`MODEL_PERSON` or `MODEL_POSE`) is needed to see the feet. With a
face-only model, method 2 uses the face fallback, which only works when the drone is at least 1 m above the person's face.

Each JSON line then includes `method1_size_m`, `method2_ground_m`, `ground_distance_m`, `rangefinder_m`, `cues` and the `pose` that was used.

## MAVLink commands sent (`USE_MAVLINK 1`)

* `HEARTBEAT` at 1 Hz (type `ONBOARD_CONTROLLER`).
* `SET_POSITION_TARGET_LOCAL_NED` every frame, in `MAV_FRAME_BODY_OFFSET_NED` with `type_mask = 1479`
  (velocity + yaw rate): `yaw_rate` turns toward the target, `vz` climbs/descends (`PITCH_MODE 1`, the default),
  and `vx` keeps `FOLLOW_DISTANCE_M` in follow mode only.
  ArduPilot Copter obeys this **only in GUIDED mode** and stops by itself if commands stop for about 3 s.
  When the target is lost, the sketch sends zero rates, so the drone hovers; in follow mode it turns on the spot
  at `SEARCH_YAW_DPS` toward where the person was last seen.
* `PITCH_MODE 1` (default): up/down error becomes climb/descend. `PITCH_MODE 0`: `GIMBAL_MANAGER_SET_PITCHYAW`
  with a pitch rate (needs a MAVLink gimbal manager on the FC). `PITCH_MODE 2`: ignored.

## Flight modes on the ESP32

`DEFAULT_MODE` in `config.h`, or over USB serial: `MODE FOLLOW`, `MODE TRIPOD`, `MODE GROUP`, and `RESET`
(follow: pick a new person). Same behaviour as Python, except follow mode can't see clothes colours on the ESP32,
so after losing its person it only takes someone back when exactly one person is in view. Hand gestures need a
camera image and a hand model, so they don't run on the Grove/ESP32.

`firmware/host_test/` compiles the real sketch on a PC against a fake Grove module and checks the
MAVLink bytes with pymavlink (`pytest tests/test_firmware_parity.py`).
This project has not been compiled with the ESP32 toolchain or flown yet. Bench-test first (see LIMITATIONS).
