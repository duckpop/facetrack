// aimcore.h - C++ port of the facetrack core (camera model, aim angles,
// distance estimation, target selection, rate controller).
//
// No Arduino or STL-container dependencies, no heap: compiles on an ESP32
// (Arduino / ESP-IDF) and on a desktop with g++ (see ../host_test) so the
// maths can be checked against the Python implementation.
//
// Conventions match the Python package:
//   pixels: origin top-left, +x right, +y down
//   yaw > 0 = turn right, pitch > 0 = tilt up, degrees
//   distances in metres
#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

namespace aimcore {

static const float RAD2DEG = 57.29577951308232f;
static const float DEG2RAD = 0.017453292519943295f;

// ----------------------------------------------------------------- camera
struct Camera {
  float width, height, fx, fy, cx, cy;
  float k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;  // OpenCV distortion

  static Camera fromFov(float w, float h, float hfov_deg, float vfov_deg = 0, float dfov_deg = 0) {
    Camera c{};
    c.width = w; c.height = h; c.cx = w / 2; c.cy = h / 2;
    float fx = 0, fy = 0;
    if (hfov_deg > 0) fx = (w / 2) / tanf(hfov_deg * DEG2RAD / 2);
    if (vfov_deg > 0) fy = (h / 2) / tanf(vfov_deg * DEG2RAD / 2);
    if (fx == 0 && fy == 0 && dfov_deg > 0) fx = fy = (sqrtf(w * w + h * h) / 2) / tanf(dfov_deg * DEG2RAD / 2);
    c.fx = fx > 0 ? fx : fy;
    c.fy = fy > 0 ? fy : fx;
    return c;
  }
  static Camera fromSensor(float w, float h, float focal_mm, float sensor_w_mm, float sensor_h_mm = 0) {
    Camera c{};
    if (sensor_h_mm <= 0) sensor_h_mm = sensor_w_mm * h / w;
    c.width = w; c.height = h; c.cx = w / 2; c.cy = h / 2;
    c.fx = focal_mm * w / sensor_w_mm;
    c.fy = focal_mm * h / sensor_h_mm;
    return c;
  }
  Camera scaled(float nw, float nh) const {
    Camera c = *this;
    float sx = nw / width, sy = nh / height;
    c.width = nw; c.height = nh; c.fx *= sx; c.fy *= sy; c.cx *= sx; c.cy *= sy;
    return c;
  }
  // Centre-crop to the model's aspect ratio, then resize (same as Python for_model_input "crop").
  Camera forModelInput(float mw, float mh) const {
    float ta = mw / mh, cw = width, ch = height;
    if (width / height > ta) cw = roundf(height * ta); else ch = roundf(width / ta);
    Camera c = *this;
    c.cx -= (width - cw) / 2; c.cy -= (height - ch) / 2; c.width = cw; c.height = ch;
    return c.scaled(mw, mh);
  }
  float hfovDeg() const { return 2 * atanf(width / (2 * fx)) * RAD2DEG; }
  float vfovDeg() const { return 2 * atanf(height / (2 * fy)) * RAD2DEG; }

  void undistort(float u, float v, float &x, float &y) const {
    x = (u - cx) / fx; y = (v - cy) / fy;
    if (k1 == 0 && k2 == 0 && p1 == 0 && p2 == 0 && k3 == 0) return;
    float x0 = x, y0 = y;
    for (int i = 0; i < 8; i++) {
      float r2 = x * x + y * y;
      float rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
      float dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
      float dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
      x = (x0 - dx) / rad; y = (y0 - dy) / rad;
    }
  }
  float angleBetween(float u1, float v1, float u2, float v2) const {
    float x1, y1, x2, y2;
    undistort(u1, v1, x1, y1); undistort(u2, v2, x2, y2);
    float n1 = sqrtf(x1 * x1 + y1 * y1 + 1), n2 = sqrtf(x2 * x2 + y2 * y2 + 1);
    float d = (x1 * x2 + y1 * y2 + 1) / (n1 * n2);
    d = d > 1 ? 1 : (d < -1 ? -1 : d);
    return acosf(d);
  }
};

// ------------------------------------------------------------------ types
struct Box { float x, y, w, h; };  // top-left + size, pixels
inline Box boxFromCenter(float cx, float cy, float w, float h) { return Box{cx - w / 2, cy - h / 2, w, h}; }

struct Aim {
  float u, v;            // pixel aimed at
  float dx, dy;          // offset from principal point, px (+right, +down)
  float nx, ny;          // offset / half image size (-1..1)
  float yaw_deg, pitch_deg;
};

inline Aim aimAt(const Camera &c, float u, float v) {
  Aim a{};
  float x, y;
  c.undistort(u, v, x, y);
  a.u = u; a.v = v; a.dx = u - c.cx; a.dy = v - c.cy;
  a.nx = a.dx / (c.width / 2); a.ny = a.dy / (c.height / 2);
  a.yaw_deg = atan2f(x, 1.0f) * RAD2DEG;
  a.pitch_deg = atan2f(-y, sqrtf(x * x + 1)) * RAD2DEG;
  return a;
}

// --------------------------------------------------------------- distance
enum Method : uint8_t { M_FACE_WIDTH = 0, M_FACE_HEIGHT, M_IPD, M_BODY_HEIGHT, M_GROUND, M_GROUND_FACE, M_RANGE, M_COUNT };
static const char *const METHOD_NAMES[M_COUNT] = {"face_width", "face_height", "ipd", "body_height",
                                                  "ground_plane", "ground_plane_face", "rangefinder"};
static const int N_SIZE_METHODS = 4;  // the first four are body-size cues (method 1)

struct Distances {
  float d[M_COUNT];      // each cue, NAN when not available
  float sigma[M_COUNT];
  float size;            // METHOD 1: all body-size cues fused (NAN if none)
  float size_sigma;
  float ground;          // METHOD 2: ground plane, slant distance to the face (NAN if none)
  float ground_h;        // METHOD 2: horizontal distance to the person's feet
  float combined;        // method 1 + method 2 + rangefinder, inverse-variance
};

inline float angularDistance(float size_m, float theta) {
  return theta > 0 ? size_m / (2 * tanf(theta / 2)) : NAN;
}

struct Landmarks {
  bool has_eyes = false;
  float lx = 0, ly = 0, rx = 0, ry = 0;   // eye centres
};

// Camera height above the people's ground + orientation (for method 2).
struct CameraPose {
  bool valid = false;
  float height_m = NAN;
  float tilt_down_deg = 0;   // optical axis below horizon
  float roll_deg = 0;        // + = right side down
};

// body pitch/roll from MAVLink ATTITUDE (nose up +, right down +); mount tilt
// below the nose; gimbal_pitch_deg (earth frame, up +) or NAN for a fixed mount.
inline CameraPose poseFromFlightController(float height_m, float body_pitch_deg, float body_roll_deg,
                                           float mount_tilt_down_deg, float gimbal_pitch_deg = NAN) {
  CameraPose p;
  if (isnan(height_m)) return p;
  p.valid = true; p.height_m = height_m;
  if (!isnan(gimbal_pitch_deg)) { p.tilt_down_deg = -gimbal_pitch_deg; p.roll_deg = 0; }
  else { p.tilt_down_deg = mount_tilt_down_deg - body_pitch_deg; p.roll_deg = body_roll_deg; }
  return p;
}

inline float depressionDeg(const Camera &c, float u, float v, const CameraPose &p) {
  float x, y;
  c.undistort(u, v, x, y);
  float r = p.roll_deg * DEG2RAD, t = p.tilt_down_deg * DEG2RAD;
  float xr = x * cosf(r) - y * sinf(r), yr = x * sinf(r) + y * cosf(r);
  float yl = yr * cosf(t) + sinf(t), zl = -yr * sinf(t) + cosf(t);
  return atan2f(yl, hypotf(xr, zl)) * RAD2DEG;
}

struct DistanceConfig {
  float face_width_m = 0.150f;
  float face_height_m = 0.200f;
  float ipd_m = 0.063f;
  float person_height_m = 1.70f;
  float sigma_face_width = 0.15f, sigma_face_height = 0.25f, sigma_ipd = 0.12f, sigma_body = 0.15f;
  float min_px = 4.0f;
  float face_above_ground_m = 1.60f;
  float angle_sigma_deg = 1.0f, height_rel_sigma = 0.08f, min_depression_deg = 2.0f;
  float rangefinder_beam_deg = 5.0f, rangefinder_rel_sigma = 0.05f;
};

inline float groundSigma(float dep_rad, const DistanceConfig &cfg, float extra = 0) {
  float ang = cfg.angle_sigma_deg * DEG2RAD / fmaxf(1e-6f, sinf(dep_rad) * cosf(dep_rad));
  return sqrtf(cfg.height_rel_sigma * cfg.height_rel_sigma + ang * ang + extra * extra);
}

inline void fuseInto(const float *d, const float *sig, int n, float &out, float &out_sigma) {
  float num = 0, den = 0, iv = 0;
  for (int i = 0; i < n; i++) {
    if (isnan(d[i]) || sig[i] <= 0) continue;
    float var = (sig[i] * d[i]) * (sig[i] * d[i]);
    num += d[i] / var; den += 1 / var; iv += 1 / (sig[i] * sig[i]);
  }
  out = den > 0 ? num / den : NAN;
  out_sigma = iv > 0 ? 1 / sqrtf(iv) : 0;
}

// face: may be null.  face_is_guess: face box was inferred (body box or keypoints).
// person: may be null.  pose: camera height/tilt (method 2; pass an invalid pose to skip).
// range_m: forward rangefinder reading or NAN.  aim: the face's aim (for the rangefinder beam check).
inline Distances estimateDistances(const Camera &c, const Box *face, bool face_is_guess,
                                   const Landmarks &lm, const Box *person, const DistanceConfig &cfg,
                                   const CameraPose &pose = CameraPose(), float range_m = NAN,
                                   const Aim *aim = nullptr) {
  Distances r;
  for (int i = 0; i < M_COUNT; i++) { r.d[i] = NAN; r.sigma[i] = 0; }
  r.ground = r.ground_h = NAN;
  if (face && !face_is_guess) {
    float fcx = face->x + face->w / 2, fcy = face->y + face->h / 2;
    if (face->w >= cfg.min_px) {
      r.d[M_FACE_WIDTH] = angularDistance(cfg.face_width_m, c.angleBetween(face->x, fcy, face->x + face->w, fcy));
      r.sigma[M_FACE_WIDTH] = cfg.sigma_face_width;
    }
    if (face->h >= cfg.min_px) {
      r.d[M_FACE_HEIGHT] = angularDistance(cfg.face_height_m, c.angleBetween(fcx, face->y, fcx, face->y + face->h));
      r.sigma[M_FACE_HEIGHT] = cfg.sigma_face_height;
    }
  }
  if (lm.has_eyes && hypotf(lm.lx - lm.rx, lm.ly - lm.ry) >= cfg.min_px) {
    r.d[M_IPD] = angularDistance(cfg.ipd_m, c.angleBetween(lm.lx, lm.ly, lm.rx, lm.ry));
    r.sigma[M_IPD] = cfg.sigma_ipd;
  }
  bool person_ok = person && person->h >= cfg.min_px;
  if (person_ok && person->y > 1 && person->y + person->h < c.height - 1) {
    float pcx = person->x + person->w / 2;
    r.d[M_BODY_HEIGHT] = angularDistance(cfg.person_height_m, c.angleBetween(pcx, person->y, pcx, person->y + person->h));
    r.sigma[M_BODY_HEIGHT] = cfg.sigma_body;
  }
  fuseInto(r.d, r.sigma, N_SIZE_METHODS, r.size, r.size_sigma);
  if (r.size_sigma > 0 && r.size_sigma < 0.10f) r.size_sigma = 0.10f;  // cues share the person-size bias

  // ---- method 2: ground plane
  if (pose.valid && pose.height_m > 0) {
    if (person_ok && person->y + person->h < c.height - 1) {
      float dep = depressionDeg(c, person->x + person->w / 2, person->y + person->h, pose);
      if (dep >= cfg.min_depression_deg) {
        float g = pose.height_m / tanf(dep * DEG2RAD);
        r.ground_h = g;
        r.d[M_GROUND] = hypotf(g, pose.height_m - cfg.face_above_ground_m);
        r.sigma[M_GROUND] = groundSigma(dep * DEG2RAD, cfg);
      }
    }
    float dh = pose.height_m - cfg.face_above_ground_m;
    if (isnan(r.d[M_GROUND]) && face && fabsf(dh) >= 1.0f) {
      float dep = depressionDeg(c, face->x + face->w / 2, face->y + face->h / 2, pose);
      if (dep * dh > 0 && fabsf(dep) >= cfg.min_depression_deg) {
        float g = fabsf(dh) / tanf(fabsf(dep) * DEG2RAD);
        r.ground_h = g;
        r.d[M_GROUND_FACE] = hypotf(g, dh);
        r.sigma[M_GROUND_FACE] = groundSigma(fabsf(dep) * DEG2RAD, cfg, 0.15f / fabsf(dh));
      }
    }
    r.ground = !isnan(r.d[M_GROUND]) ? r.d[M_GROUND] : r.d[M_GROUND_FACE];
  }
  // ---- optional rangefinder
  if (!isnan(range_m) && range_m > 0 && aim && fabsf(aim->yaw_deg) <= cfg.rangefinder_beam_deg / 2 &&
      fabsf(aim->pitch_deg) <= cfg.rangefinder_beam_deg / 2) {
    r.d[M_RANGE] = range_m; r.sigma[M_RANGE] = cfg.rangefinder_rel_sigma;
  }
  // ---- combined
  float parts[3] = {r.size, r.ground, r.d[M_RANGE]};
  float gs = !isnan(r.d[M_GROUND]) ? r.sigma[M_GROUND] : r.sigma[M_GROUND_FACE];
  float sigs[3] = {r.size_sigma, gs, r.sigma[M_RANGE]};
  float dummy;
  fuseInto(parts, sigs, 3, r.combined, dummy);
  return r;
}

// Guess a head box from a body box (body-only detector).
inline Box faceFromPerson(const Box &p) {
  bool full_body = p.h > 1.8f * p.w;
  float head_h = full_body ? p.h / 7.5f : p.h / 3.5f;
  float head_w = fminf(p.w, head_h * 0.8f);
  return boxFromCenter(p.x + p.w / 2, p.y + head_h * 0.55f, head_w, head_h);
}

// -------------------------------------------------------- target tracking
// Flight modes (same as pipeline.MODES in Python):
//   FOLLOW  lock onto the first person; never switch to someone else.  After losing them,
//           re-lock only when exactly one person is in view (no clothes colours on the ESP32).
//   TRIPOD  one person, whoever is there: turn + up/down only.
//   GROUP   centre the box around everyone: turn + up/down only.
enum Mode { FOLLOW = 0, TRIPOD = 1, GROUP = 2 };
static const char *MODE_NAMES[] = {"follow", "tripod", "group"};

struct Target {
  bool valid = false;
  Box face{};
  bool face_is_guess = false;
  Landmarks lm;
  bool has_person = false;
  Box person{};
  float score = 0;
};

// Tiny single-target tracker: follow the target closest to where the last one was.
class StickyTracker {
 public:
  float max_jump = 1.5f;   // in face widths
  int max_missed = 8;
  float smooth = 0.5f;     // EMA on box + distance
  bool follow = false;     // FOLLOW mode: never hand the lock to another person

  // candidates: n targets this frame. Returns index chosen or -1.
  int update(const Target *cands, int n) {
    int best = -1;
    if (locked_) {
      float bd = 1e9f;
      for (int i = 0; i < n; i++) {
        float d = hypotf(cx(cands[i].face) - cx(box_), cy(cands[i].face) - cy(box_)) / fmaxf(box_.w, 1.0f);
        if (d < bd && d <= max_jump) { bd = d; best = i; }
      }
    }
    if (best < 0) {
      if (follow && locked_) {
        // our person is gone: only take someone back when they are the only one in view
        lost_ = true;
        if (n != 1) return -1;
        best = 0;
        box_ = cands[0].face;
        dist_ = NAN;
      } else {
        // not locked (or tripod): coast a few frames with nobody visible, else take the largest
        if (n == 0) {
          if (locked_ && ++missed_ > max_missed) { locked_ = false; dist_ = NAN; }
          return -1;
        }
        float ba = 0;
        for (int i = 0; i < n; i++) {
          float a = cands[i].face.w * cands[i].face.h;
          if (a > ba) { ba = a; best = i; }
        }
        box_ = cands[best].face;
        dist_ = NAN;
      }
    } else {
      const Box &b = cands[best].face;
      box_.x += smooth * (b.x - box_.x); box_.y += smooth * (b.y - box_.y);
      box_.w += smooth * (b.w - box_.w); box_.h += smooth * (b.h - box_.h);
    }
    locked_ = true; missed_ = 0; lost_ = false;
    return best;
  }
  void reset() { locked_ = false; lost_ = false; missed_ = 0; dist_ = NAN; }
  float smoothDistance(float d) {
    if (isnan(d)) return dist_;
    dist_ = isnan(dist_) ? d : dist_ + smooth * (d - dist_);
    return dist_;
  }
  const Box &box() const { return box_; }
  bool locked() const { return locked_; }
  bool lost() const { return lost_; }   // FOLLOW: locked person not in view

 private:
  static float cx(const Box &b) { return b.x + b.w / 2; }
  static float cy(const Box &b) { return b.y + b.h / 2; }
  bool locked_ = false, lost_ = false;
  int missed_ = 0;
  Box box_{};
  float dist_ = NAN;
};

// ------------------------------------------------------------- controller
// Port of facetrack/control.py (kept in parity by tests/test_firmware_parity.py).
enum Vertical { V_CLIMB = 0, V_GIMBAL = 1, V_OFF = 2 };

struct ControlConfig {
  float kp_yaw = 1.5f, kd_yaw = 0.1f, kp_pitch = 1.5f, kd_pitch = 0.1f;
  float deadband_deg = 2.0f;
  float max_yaw_rate_dps = 45.0f, max_pitch_rate_dps = 30.0f;
  int vertical = V_CLIMB;            // what up/down error drives
  float kp_climb = 0.03f, max_climb_mps = 0.5f;
  float follow_distance_m = 4.0f;    // FOLLOW mode keeps this distance
  float kp_distance = 0.4f, max_speed_mps = 0.5f;
  float max_accel_mps2 = 0.5f;       // smooth speed changes (0 = off)
  float search_yaw_dps = 20.0f;      // FOLLOW mode, person lost: turn on the spot (0 = off)
  float lost_timeout_s = 0.5f;
};

struct Command {
  bool valid;
  float yaw_rate_dps, pitch_rate_dps, forward_mps, climb_mps;
  bool searching;
};

class AimController {
 public:
  ControlConfig cfg;
  Command update(const Aim *aim, float distance_m, float t_s, int mode = TRIPOD, int search_dir = 0) {
    Command c{false, 0, 0, 0, 0, false};
    if (!aim) {
      bool lost_long = !have_seen_ || t_s - last_seen_ > cfg.lost_timeout_s;
      if (lost_long) have_prev_ = false;
      if (mode == FOLLOW && search_dir != 0 && cfg.search_yaw_dps > 0 && lost_long) {
        float f = slew(fwd_, 0, t_s), cl = slew(climb_, 0, t_s);
        fwd_ = f; climb_ = cl; t_ = t_s; have_t_ = true;
        c.valid = true; c.searching = true;
        c.yaw_rate_dps = search_dir * fminf(cfg.search_yaw_dps, cfg.max_yaw_rate_dps);
        c.forward_mps = f; c.climb_mps = cl;
        return c;
      }
      fwd_ = climb_ = 0; t_ = t_s; have_t_ = true;
      return c;
    }
    float ey = dead(aim->yaw_deg), ep = dead(aim->pitch_deg), dy = 0, dp = 0;
    if (have_prev_ && t_s - pt_ > 1e-3f) { dy = (ey - pey_) / (t_s - pt_); dp = (ep - pep_) / (t_s - pt_); }
    have_prev_ = true; pt_ = t_s; pey_ = ey; pep_ = ep;
    have_seen_ = true; last_seen_ = t_s;
    float want_fwd = 0;
    if (mode == FOLLOW && !isnan(distance_m))
      want_fwd = clamp(cfg.kp_distance * (distance_m - cfg.follow_distance_m), cfg.max_speed_mps);
    float want_climb = cfg.vertical == V_CLIMB ? clamp(cfg.kp_climb * ep, cfg.max_climb_mps) : 0;
    c.pitch_rate_dps = cfg.vertical == V_GIMBAL ? clamp(cfg.kp_pitch * ep + cfg.kd_pitch * dp, cfg.max_pitch_rate_dps) : 0;
    fwd_ = slew(fwd_, want_fwd, t_s); climb_ = slew(climb_, want_climb, t_s);
    t_ = t_s; have_t_ = true;
    c.valid = true;
    c.yaw_rate_dps = clamp(cfg.kp_yaw * ey + cfg.kd_yaw * dy, cfg.max_yaw_rate_dps);
    c.forward_mps = fwd_; c.climb_mps = climb_;
    return c;
  }

 private:
  float dead(float v) const {
    if (fabsf(v) <= cfg.deadband_deg) return 0;
    return v > 0 ? v - cfg.deadband_deg : v + cfg.deadband_deg;
  }
  float slew(float cur, float want, float t_s) const {
    if (cfg.max_accel_mps2 <= 0) return want;
    float step = have_t_ ? cfg.max_accel_mps2 * fmaxf(0, t_s - t_) : 0;
    return cur + clamp(want - cur, step);
  }
  static float clamp(float v, float l) { return v > l ? l : (v < -l ? -l : v); }
  bool have_prev_ = false, have_seen_ = false, have_t_ = false;
  float pt_ = 0, pey_ = 0, pep_ = 0, last_seen_ = 0, t_ = 0, fwd_ = 0, climb_ = 0;
};

}  // namespace aimcore
