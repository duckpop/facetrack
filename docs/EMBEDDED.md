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
| `MODEL_FACE` (default) | a face detection model | the face box | `face_width` + `face_height` |
| `MODEL_POSE` | a YOLOv8 pose model (COCO 17 keypoints) | eyes/nose keypoints | `ipd` + `body_height` |
| `MODEL_PERSON` | person detection | **guessed** from the top of the body box | `body_height` only |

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
to set the focal length), `MODE GROUP`, `MODE STICKY`.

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

## MAVLink commands sent (`USE_MAVLINK 1`)

* `HEARTBEAT` at 1 Hz (type `ONBOARD_CONTROLLER`).
* `SET_POSITION_TARGET_LOCAL_NED` every frame, in `MAV_FRAME_BODY_OFFSET_NED` with `type_mask = 1479`
  (velocity + yaw rate): `yaw_rate` turns toward the target, and `vx` holds distance if `HOLD_DISTANCE_M` is set.
  ArduPilot Copter obeys this **only in GUIDED mode** and stops by itself if commands stop for about 3 s.
  When the target is lost, the sketch sends zero rates, so the drone hovers.
* `PITCH_MODE 0`: `GIMBAL_MANAGER_SET_PITCHYAW` with a pitch rate (needs a MAVLink gimbal manager on the FC).
  `PITCH_MODE 1`: fixed camera, so pitch error becomes climb/descend velocity. `PITCH_MODE 2`: pitch is ignored.

`firmware/host_test/` compiles the real sketch on a PC against a fake Grove module and checks the
MAVLink bytes with pymavlink (`pytest tests/test_firmware_parity.py`).
This project has not been compiled with the ESP32 toolchain or flown yet. Bench-test first (see LIMITATIONS).
