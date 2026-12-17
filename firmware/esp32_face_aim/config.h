// config.h - edit this for your camera, model and drone.
#pragma once

// ---------------------------------------------------------------- camera
// The Grove Vision AI V2 reports boxes in pixels of the *model input* image
// (e.g. 192x192 or 240x240), not the sensor's native resolution.  Describe
// the optics of the full sensor frame, and the firmware derives the
// intrinsics of the centre-cropped model input (see Camera::forModelInput).
//
// Best: calibrate.  Run `facetrack-grove --image --save-frames frames/` on a
// laptop, then `facetrack-calibrate --images "frames/*.jpg" ...` and copy
// fx/fy/cx/cy (they are already in model-input pixels) into CAM_USE_CALIB.
#define MODEL_W 192            // model input width  (check the model card on SenseCraft)
#define MODEL_H 192            // model input height
#define SENSOR_FRAME_W 640     // frame the module captures before cropping/resizing
#define SENSOR_FRAME_H 480
#define CAM_DFOV_DEG 62.0f     // OV5647-62 kit camera; set 0 if you give HFOV instead
#define CAM_HFOV_DEG 0.0f
// Alternatively lens + sensor (mm).  Leave 0 to use FOV.
#define CAM_FOCAL_MM 0.0f
#define CAM_SENSOR_W_MM 0.0f

#define CAM_USE_CALIB 0        // 1 = use the calibrated numbers below instead
#define CALIB_FX 0.0f
#define CALIB_FY 0.0f
#define CALIB_CX 0.0f
#define CALIB_CY 0.0f

// ----------------------------------------------------------------- model
// What the deployed SSCMA model outputs:
//   MODEL_FACE   single-class face detector   -> face_width + face_height distances
//   MODEL_PERSON person detector               -> head position guessed, body_height distance
//   MODEL_POSE   YOLOv8-pose (COCO keypoints)  -> face from eyes/nose, ipd + body_height distances
#define MODEL_FACE 0
#define MODEL_PERSON 1
#define MODEL_POSE 2
#ifndef MODEL_KIND
#define MODEL_KIND MODEL_FACE
#endif
#define PERSON_TARGET_ID 0     // class id of "person" for multi-class models
#define MIN_SCORE 50           // 0-100

// --------------------------------------------------------------- distance
#define FACE_WIDTH_M 0.150f
#define FACE_HEIGHT_M 0.200f
#define IPD_M 0.063f
#define PERSON_HEIGHT_M 1.70f

// ------------------------------------------- method 2: ground-plane distance
// Needs the camera's height above the ground and its tilt.  With USE_MAVLINK 1
// these come live from the flight controller (downward rangefinder if fitted,
// else altitude above home; ATTITUDE or gimbal attitude for tilt).  The fixed
// values below are used when there is no live data (bench tests, a pole mount).
#define CAM_HEIGHT_M NAN       // e.g. 1.2f on a tripod; NAN = method 2 off without MAVLink
#define CAM_TILT_DOWN_DEG 0.0f // fixed camera tilt below horizontal (no MAVLink)
#define MOUNT_TILT_DOWN_DEG 0.0f  // camera angle below the drone's nose (fixed mount, with MAVLink)
#define CAM_ON_GIMBAL 0        // 1 = use GIMBAL_DEVICE_ATTITUDE_STATUS pitch instead of airframe attitude
#define RANGEFINDER_BEAM_DEG 5.0f // forward rangefinder beam width (VL53L1X ~27, TF-Luna ~2)

// -------------------------------------------------------------- control
#define KP_YAW 1.5f
#define KP_PITCH 1.5f
#define DEADBAND_DEG 2.0f
#define MAX_YAW_RATE_DPS 30.0f
#define MAX_PITCH_RATE_DPS 20.0f

// Flight mode at boot (change live over USB serial: MODE FOLLOW / MODE TRIPOD / MODE GROUP):
//   MODE_FOLLOW  lock onto the first person, follow at FOLLOW_DISTANCE_M, turn to search when lost
//   MODE_TRIPOD  one person, turn + up/down only
//   MODE_GROUP   centre everyone, turn + up/down only
#define MODE_FOLLOW 0
#define MODE_TRIPOD 1
#define MODE_GROUP 2
#ifndef DEFAULT_MODE
#define DEFAULT_MODE MODE_TRIPOD
#endif
#define FOLLOW_DISTANCE_M 4.0f // follow mode keeps this distance (uses the distance estimate)
#define FOLLOW_SPEED_MPS 0.5f  // follow mode top speed: slow
#define MAX_ACCEL_MPS2 0.5f    // how fast speeds may change (smooth starts/stops)
#define SEARCH_YAW_DPS 20.0f   // follow mode, person lost: turn on the spot at this rate (0 = off)

// ---------------------------------------------------------------- output
// Text output on USB serial is always on (one JSON line per frame).
// MAVLink to the flight controller is OFF by default.  Test on the bench with
// props removed, then in SITL / a tethered or very open area.
#ifndef USE_MAVLINK
#define USE_MAVLINK 0
#endif
#define FC_BAUD 57600
#define FC_RX_PIN 44           // XIAO ESP32S3 D7
#define FC_TX_PIN 43           // XIAO ESP32S3 D6
#define MAV_SYSID 1            // flight controller system id
#define MAV_COMPID_SELF 191    // MAV_COMP_ID_ONBOARD_COMPUTER
// PITCH_MODE: what up/down error does.  1 = climb/descend the drone (default: "lift up
// and down"); 0 = send a pitch rate to a MAVLink gimbal; 2 = ignore it.
#ifndef PITCH_MODE
#define PITCH_MODE 1
#endif
#define CLIMB_PER_DEG 0.03f    // m/s per degree of pitch error (PITCH_MODE 1)
#define MAX_CLIMB_MPS 0.5f
