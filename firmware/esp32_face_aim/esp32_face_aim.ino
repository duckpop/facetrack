// esp32_face_aim.ino
//
// Seeed Grove Vision AI V2 (Himax WiseEye2, runs the detector) + XIAO ESP32S3
// (reads results over I2C, does the geometry, talks to the flight controller).
//
//   Grove Vision AI V2 --I2C 0x62--> XIAO ESP32S3 --UART MAVLink--> flight controller
//                                          \--USB serial: JSON lines for debugging
//
// Libraries (Arduino Library Manager):
//   * Seeed_Arduino_SSCMA   (Grove Vision AI V2 driver; also pulls ArduinoJson)
//   * MAVLink               (only if USE_MAVLINK 1; c_library_v2 "common" dialect)
// Board: "XIAO_ESP32S3" from the esp32 core.  Flash the face/person/pose model
// to the Grove module first with SenseCraft AI (https://sensecraft.seeed.cc).
//
// Serial commands (USB, 115200, newline terminated):
//   CAL <metres>   stand that far away facing the camera: sets focal length from your face width
//   MODE FOLLOW | MODE TRIPOD | MODE GROUP
//   RESET          follow mode: forget the person, lock onto the next one seen
//   INFO

#include <Seeed_Arduino_SSCMA.h>
#include <Wire.h>

#include "aimcore.h"
#include "config.h"

#if USE_MAVLINK
#include <MAVLink.h>
HardwareSerial FC(1);
#endif

using namespace aimcore;

SSCMA AI;
Camera cam;
DistanceConfig dcfg;
StickyTracker tracker;
AimController ctl;
int mode = DEFAULT_MODE;
static const int MAX_TARGETS = 10;
Target cands[MAX_TARGETS];

static Camera makeCamera() {
#if CAM_USE_CALIB
  Camera c{};
  c.width = MODEL_W; c.height = MODEL_H; c.fx = CALIB_FX; c.fy = CALIB_FY; c.cx = CALIB_CX; c.cy = CALIB_CY;
  return c;
#else
  Camera full = (CAM_FOCAL_MM > 0 && CAM_SENSOR_W_MM > 0)
                    ? Camera::fromSensor(SENSOR_FRAME_W, SENSOR_FRAME_H, CAM_FOCAL_MM, CAM_SENSOR_W_MM)
                    : Camera::fromFov(SENSOR_FRAME_W, SENSOR_FRAME_H, CAM_HFOV_DEG, 0, CAM_DFOV_DEG);
  return full.forModelInput(MODEL_W, MODEL_H);
#endif
}

// Convert this frame's SSCMA results into candidate targets.
static int collectTargets() {
  int n = 0;
#if MODEL_KIND == MODEL_POSE
  for (auto &k : AI.keypoints()) {
    if (n >= MAX_TARGETS) break;
    if (k.box.score < MIN_SCORE) continue;
    Target &t = cands[n];
    t = Target{};
    t.has_person = true;
    t.person = boxFromCenter(k.box.x, k.box.y, k.box.w, k.box.h);
    t.score = k.box.score / 100.0f;
    // COCO order: 0 nose, 1 left eye, 2 right eye, 3 left ear, 4 right ear
    if (k.points.size() >= 3 && k.points[1].score >= 30 && k.points[2].score >= 30) {
      t.lm.has_eyes = true;
      t.lm.lx = k.points[1].x; t.lm.ly = k.points[1].y;
      t.lm.rx = k.points[2].x; t.lm.ry = k.points[2].y;
      float ex = (t.lm.lx + t.lm.rx) / 2, ey = (t.lm.ly + t.lm.ry) / 2;
      float ipd = hypotf(t.lm.lx - t.lm.rx, t.lm.ly - t.lm.ry);
      float w = fmaxf(ipd * 2.4f, 4.0f);
      t.face = boxFromCenter(ex, ey + 0.1f * w, w, w * 1.25f);
      t.face_is_guess = true;  // box built from landmarks: use ipd, not box size
    } else {
      t.face = faceFromPerson(t.person);
      t.face_is_guess = true;
    }
    n++;
  }
#else
  for (auto &b : AI.boxes()) {
    if (n >= MAX_TARGETS) break;
    if (b.score < MIN_SCORE) continue;
    Target &t = cands[n];
    t = Target{};
    Box box = boxFromCenter(b.x, b.y, b.w, b.h);  // SSCMA boxes are centre-based
    t.score = b.score / 100.0f;
#if MODEL_KIND == MODEL_FACE
    t.face = box;
#else
    if (b.target != PERSON_TARGET_ID) continue;
    t.has_person = true;
    t.person = box;
    t.face = faceFromPerson(box);
    t.face_is_guess = true;
#endif
    n++;
  }
#endif
  return n;
}

// Live flight data (filled from MAVLink); timestamps for staleness checks.
struct FlightData {
  float pitch = NAN, roll = NAN, rel_alt = NAN, agl = NAN, fwd = NAN, gimbal_pitch = NAN;
  uint32_t t_att = 0, t_alt = 0, t_agl = 0, t_fwd = 0, t_gim = 0;
} fd;
static const uint32_t STALE_MS = 1000;
static inline bool fresh(uint32_t t) { return t != 0 && millis() - t < STALE_MS; }

static CameraPose currentPose() {
  float h = fresh(fd.t_agl) ? fd.agl : (fresh(fd.t_alt) ? fd.rel_alt : NAN);
  if (!isnan(h) && fresh(fd.t_att)) {
    float gp = (CAM_ON_GIMBAL && fresh(fd.t_gim)) ? fd.gimbal_pitch : NAN;
    return poseFromFlightController(h, fd.pitch, fd.roll, MOUNT_TILT_DOWN_DEG, gp);
  }
  CameraPose p;  // fixed fallback from config.h
  if (!isnan(CAM_HEIGHT_M)) { p.valid = true; p.height_m = CAM_HEIGHT_M; p.tilt_down_deg = CAM_TILT_DOWN_DEG; }
  return p;
}
static float currentRange() { return fresh(fd.t_fwd) ? fd.fwd : NAN; }

#if USE_MAVLINK
static void mavSend(mavlink_message_t &msg) {
  uint8_t buf[MAVLINK_MAX_PACKET_LEN];
  uint16_t len = mavlink_msg_to_send_buffer(buf, &msg);
  FC.write(buf, len);
}

static void mavRequestStreams() {
  // MAV_CMD_SET_MESSAGE_INTERVAL: ATTITUDE, GLOBAL_POSITION_INT, DISTANCE_SENSOR, GIMBAL_DEVICE_ATTITUDE_STATUS
  const uint32_t ids[] = {30, 33, 132, 285};
  for (uint32_t id : ids) {
    mavlink_message_t msg;
    mavlink_msg_command_long_pack(MAV_SYSID, MAV_COMPID_SELF, &msg, MAV_SYSID, 1, MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                  (float)id, 50000 /* us = 20 Hz */, 0, 0, 0, 0, 0);
    mavSend(msg);
  }
}

static void mavReceive() {
  mavlink_message_t msg;
  mavlink_status_t st;
  uint32_t now = millis();
  while (FC.available()) {
    if (!mavlink_parse_char(MAVLINK_COMM_0, (uint8_t)FC.read(), &msg, &st)) continue;
    if (msg.sysid != MAV_SYSID) continue;
    switch (msg.msgid) {
      case MAVLINK_MSG_ID_ATTITUDE: {
        mavlink_attitude_t a; mavlink_msg_attitude_decode(&msg, &a);
        fd.pitch = a.pitch * RAD2DEG; fd.roll = a.roll * RAD2DEG; fd.t_att = now | 1; break;
      }
      case MAVLINK_MSG_ID_GLOBAL_POSITION_INT: {
        mavlink_global_position_int_t g; mavlink_msg_global_position_int_decode(&msg, &g);
        fd.rel_alt = g.relative_alt / 1000.0f; fd.t_alt = now | 1; break;
      }
      case MAVLINK_MSG_ID_DISTANCE_SENSOR: {
        mavlink_distance_sensor_t d; mavlink_msg_distance_sensor_decode(&msg, &d);
        if (d.current_distance < d.min_distance || d.current_distance > d.max_distance) break;
        if (d.orientation == MAV_SENSOR_ROTATION_PITCH_270) { fd.agl = d.current_distance / 100.0f; fd.t_agl = now | 1; }
        else if (d.orientation == MAV_SENSOR_ROTATION_NONE) { fd.fwd = d.current_distance / 100.0f; fd.t_fwd = now | 1; }
        break;
      }
      case MAVLINK_MSG_ID_GIMBAL_DEVICE_ATTITUDE_STATUS: {
        mavlink_gimbal_device_attitude_status_t g; mavlink_msg_gimbal_device_attitude_status_decode(&msg, &g);
        float w = g.q[0], x = g.q[1], y = g.q[2], z = g.q[3];
        float sp = 2 * (w * y - z * x);
        sp = sp > 1 ? 1 : (sp < -1 ? -1 : sp);
        fd.gimbal_pitch = asinf(sp) * RAD2DEG; fd.t_gim = now | 1; break;
      }
    }
  }
}

static void mavHeartbeat() {
  mavlink_message_t msg;
  mavlink_msg_heartbeat_pack(MAV_SYSID, MAV_COMPID_SELF, &msg, MAV_TYPE_ONBOARD_CONTROLLER,
                             MAV_AUTOPILOT_INVALID, 0, 0, MAV_STATE_ACTIVE);
  mavSend(msg);
}

// Body-frame velocity + yaw-rate command.  ArduPilot obeys it in GUIDED mode
// only, and stops by itself if commands stop arriving for ~3 s.
static void mavCommand(const Command &c) {
  float vx = c.valid ? c.forward_mps : 0, yaw_rate = c.valid ? c.yaw_rate_dps * DEG2RAD : 0;
  float vz = c.valid ? -c.climb_mps : 0;  // NED: +z is down
  const uint16_t TYPE_MASK_VEL_YAWRATE = 0x05C7;  // 1479: use vx,vy,vz + yaw_rate
  mavlink_message_t msg;
  mavlink_msg_set_position_target_local_ned_pack(
      MAV_SYSID, MAV_COMPID_SELF, &msg, millis(), MAV_SYSID, 1, MAV_FRAME_BODY_OFFSET_NED,
      TYPE_MASK_VEL_YAWRATE, 0, 0, 0, vx, 0, vz, 0, 0, 0, 0, yaw_rate);
  mavSend(msg);
#if PITCH_MODE == 0
  mavlink_msg_gimbal_manager_set_pitchyaw_pack(
      MAV_SYSID, MAV_COMPID_SELF, &msg, MAV_SYSID, 1, 0, 0, NAN, NAN,
      c.valid ? c.pitch_rate_dps * DEG2RAD : 0, NAN);
  mavSend(msg);
#endif
}
#endif

static void handleSerialCommands(float last_face_w_px) {
  static String line;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch != '\n') { line += ch; continue; }
    line.trim();
    if (line.startsWith("CAL ")) {
      float d = line.substring(4).toFloat();
      if (d > 0 && last_face_w_px > 4) {
        float f = last_face_w_px * d / dcfg.face_width_m;
        cam.fx = cam.fy = f;
        Serial.printf("{\"cal\":{\"fx\":%.2f,\"hfov_deg\":%.2f}}\n", f, cam.hfovDeg());
      } else {
        Serial.println("{\"error\":\"CAL needs a distance and a visible face\"}");
      }
    } else if (line.startsWith("MODE ")) {
      String m = line.substring(5);
      m.toUpperCase();
      int nm = m == "FOLLOW" || m == "STICKY" ? FOLLOW : m == "TRIPOD" ? TRIPOD : m == "GROUP" ? GROUP : -1;
      if (nm < 0) {
        Serial.println("{\"error\":\"MODE FOLLOW | TRIPOD | GROUP\"}");
      } else {
        mode = nm;
        tracker.follow = mode == FOLLOW;
        tracker.reset();
        Serial.printf("{\"mode\":\"%s\"}\n", MODE_NAMES[mode]);
      }
    } else if (line == "RESET") {
      tracker.reset();
      Serial.println("{\"reset\":true}");
    } else if (line == "INFO") {
      Serial.printf("{\"cam\":{\"w\":%.0f,\"h\":%.0f,\"fx\":%.2f,\"fy\":%.2f,\"cx\":%.2f,\"cy\":%.2f,"
                    "\"hfov\":%.2f,\"vfov\":%.2f}}\n",
                    cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, cam.hfovDeg(), cam.vfovDeg());
    }
    line = "";
  }
}

static void printJsonNum(const char *key, float v, bool comma = true) {
  if (isnan(v)) Serial.printf("\"%s\":null", key); else Serial.printf("\"%s\":%.3f", key, v);
  if (comma) Serial.print(',');
}

void setup() {
  Serial.begin(115200);
  AI.begin();  // I2C, address 0x62
#if USE_MAVLINK
  FC.begin(FC_BAUD, SERIAL_8N1, FC_RX_PIN, FC_TX_PIN);
#endif
  cam = makeCamera();
  dcfg.face_width_m = FACE_WIDTH_M; dcfg.face_height_m = FACE_HEIGHT_M;
  dcfg.ipd_m = IPD_M; dcfg.person_height_m = PERSON_HEIGHT_M;
  dcfg.rangefinder_beam_deg = RANGEFINDER_BEAM_DEG;
  ctl.cfg.kp_yaw = KP_YAW; ctl.cfg.kp_pitch = KP_PITCH; ctl.cfg.deadband_deg = DEADBAND_DEG;
  ctl.cfg.max_yaw_rate_dps = MAX_YAW_RATE_DPS; ctl.cfg.max_pitch_rate_dps = MAX_PITCH_RATE_DPS;
  ctl.cfg.follow_distance_m = FOLLOW_DISTANCE_M; ctl.cfg.max_speed_mps = FOLLOW_SPEED_MPS;
  ctl.cfg.max_accel_mps2 = MAX_ACCEL_MPS2; ctl.cfg.search_yaw_dps = SEARCH_YAW_DPS;
  ctl.cfg.vertical = PITCH_MODE == 1 ? V_CLIMB : PITCH_MODE == 0 ? V_GIMBAL : V_OFF;
  ctl.cfg.kp_climb = CLIMB_PER_DEG; ctl.cfg.max_climb_mps = MAX_CLIMB_MPS;
  tracker.follow = mode == FOLLOW;
  Serial.printf("{\"boot\":{\"model\":%d,\"w\":%d,\"h\":%d,\"fx\":%.2f,\"hfov\":%.2f}}\n",
                MODEL_KIND, MODEL_W, MODEL_H, cam.fx, cam.hfovDeg());
}

void loop() {
  static uint32_t last_hb = 0;
  static float last_face_w = 0;
  uint32_t now = millis();
#if USE_MAVLINK
  static bool hb_sent = false;
  if (!hb_sent || now - last_hb >= 1000) {
    mavHeartbeat();
    if (!fresh(fd.t_att) && (now / 1000) % 5 == 0) mavRequestStreams();  // until data flows
    last_hb = now; hb_sent = true;
  }
  mavReceive();
#endif
  CameraPose pose = currentPose();
  float range_m = currentRange();

  if (AI.invoke(1, false, false) != CMD_OK) {  // one inference, results only
    handleSerialCommands(last_face_w);
    return;
  }
  int n = collectTargets();

  const Aim *aim_ptr = nullptr;
  Aim aim{};
  Distances dist{};
  float target_dist = NAN;
  int chosen = -1;
  static float last_yaw = 0;
  bool group_mode = mode == GROUP;

  if (n > 0 && group_mode) {
    // aim at the centre of the box that encloses every face (same as Python)
    float x1 = 1e9f, y1 = 1e9f, x2 = -1e9f, y2 = -1e9f, sd = 0; int nd = 0;
    for (int i = 0; i < n; i++) {
      const Target &t = cands[i];
      x1 = fminf(x1, t.face.x); y1 = fminf(y1, t.face.y);
      x2 = fmaxf(x2, t.face.x + t.face.w); y2 = fmaxf(y2, t.face.y + t.face.h);
      Distances d = estimateDistances(cam, &t.face, t.face_is_guess, t.lm, t.has_person ? &t.person : nullptr,
                                      dcfg, pose);
      if (!isnan(d.combined)) { sd += d.combined; nd++; }
    }
    aim = aimAt(cam, (x1 + x2) / 2, (y1 + y2) / 2);
    aim_ptr = &aim;
    target_dist = nd ? sd / nd : NAN;
  } else {
    chosen = tracker.update(cands, n);
    if (chosen >= 0) {
      const Target &t = cands[chosen];
      const Box &b = tracker.box();  // smoothed
      aim = aimAt(cam, b.x + b.w / 2, b.y + b.h / 2);
      aim_ptr = &aim;
      dist = estimateDistances(cam, &t.face, t.face_is_guess, t.lm, t.has_person ? &t.person : nullptr,
                               dcfg, pose, range_m, &aim);
      target_dist = tracker.smoothDistance(dist.combined);
      if (!t.face_is_guess) last_face_w = t.face.w;
      last_yaw = aim.yaw_deg;
    }
  }
  bool lost = mode == FOLLOW && !aim_ptr && tracker.lost();
  int search_dir = lost ? (last_yaw >= 0 ? 1 : -1) : 0;   // turn the way they were last seen

  Command cmd = ctl.update(aim_ptr, target_dist, now / 1000.0f, mode, search_dir);
#if USE_MAVLINK
  mavCommand(cmd);
#endif

  // One JSON line per frame (same field names as the Python app).
  Serial.printf("{\"t\":%.3f,\"n\":%d,\"mode\":\"%s\",\"target\":\"%s\",", now / 1000.0f, n, MODE_NAMES[mode],
                aim_ptr ? (group_mode ? "group" : "face") : (lost ? "lost" : "none"));
  if (lost) Serial.printf("\"search\":\"%s\",", search_dir > 0 ? "right" : "left");
  if (aim_ptr && group_mode) Serial.printf("\"group_count\":%d,", n);
  if (aim_ptr) {
    printJsonNum("yaw_deg", aim.yaw_deg); printJsonNum("pitch_deg", aim.pitch_deg);
    Serial.printf("\"offset_px\":[%.1f,%.1f],", aim.dx, aim.dy);
  }
  printJsonNum("distance_m", target_dist);
  if (chosen >= 0) {
    printJsonNum("method1_size_m", dist.size);
    printJsonNum("method2_ground_m", dist.ground);
    printJsonNum("ground_distance_m", dist.ground_h);
    printJsonNum("rangefinder_m", dist.d[M_RANGE]);
    Serial.print("\"cues\":{");
    bool first = true;
    for (int i = 0; i < M_COUNT; i++) {
      if (isnan(dist.d[i])) continue;
      Serial.printf("%s\"%s\":%.3f", first ? "" : ",", METHOD_NAMES[i], dist.d[i]);
      first = false;
    }
    Serial.print("},");
  }
  if (pose.valid) Serial.printf("\"pose\":{\"height_m\":%.2f,\"tilt_down_deg\":%.2f,\"roll_deg\":%.2f},",
                                pose.height_m, pose.tilt_down_deg, pose.roll_deg);
  Serial.printf("\"cmd\":{\"valid\":%s,\"yaw_rate_dps\":%.2f,\"pitch_rate_dps\":%.2f,\"forward_mps\":%.2f,"
                "\"climb_mps\":%.2f,\"searching\":%s},",
                cmd.valid ? "true" : "false", cmd.yaw_rate_dps, cmd.pitch_rate_dps, cmd.forward_mps, cmd.climb_mps,
                cmd.searching ? "true" : "false");
  Serial.printf("\"perf_ms\":[%d,%d,%d]}\n", AI.perf().prepocess, AI.perf().inference, AI.perf().postprocess);

  handleSerialCommands(last_face_w);
}
