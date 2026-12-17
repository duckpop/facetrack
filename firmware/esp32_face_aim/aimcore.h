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
struct DistanceConfig {
  float face_width_m = 0.150f;
  float face_height_m = 0.200f;
  float ipd_m = 0.063f;
  float person_height_m = 1.70f;
  float sigma_face_width = 0.15f, sigma_face_height = 0.25f, sigma_ipd = 0.12f, sigma_body = 0.15f;
  float min_px = 4.0f;
};

enum Method : uint8_t { M_FACE_WIDTH = 0, M_FACE_HEIGHT, M_IPD, M_BODY_HEIGHT, M_COUNT };
static const char *const METHOD_NAMES[M_COUNT] = {"face_width", "face_height", "ipd", "body_height"};

struct Distances {
  float d[M_COUNT];      // NAN when the method wasn't available
  float sigma[M_COUNT];
  float fused;           // inverse-variance weighted, NAN if none
  int8_t best[2];        // indices of the two most reliable methods (-1 = none)
};

inline float angularDistance(float size_m, float theta) {
  return theta > 0 ? size_m / (2 * tanf(theta / 2)) : NAN;
}

struct Landmarks {
  bool has_eyes = false;
  float lx = 0, ly = 0, rx = 0, ry = 0;   // eye centres
};

// face: may be null.  face_is_guess: face box was inferred from a body box.
// person: may be null (body-height method).
inline Distances estimateDistances(const Camera &c, const Box *face, bool face_is_guess,
                                   const Landmarks &lm, const Box *person, const DistanceConfig &cfg) {
  Distances r;
  for (int i = 0; i < M_COUNT; i++) { r.d[i] = NAN; r.sigma[i] = 0; }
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
  if (person && person->h >= cfg.min_px && person->y > 1 && person->y + person->h < c.height - 1) {
    float pcx = person->x + person->w / 2;
    r.d[M_BODY_HEIGHT] = angularDistance(cfg.person_height_m, c.angleBetween(pcx, person->y, pcx, person->y + person->h));
    r.sigma[M_BODY_HEIGHT] = cfg.sigma_body;
  }
  // best two by sigma, then fuse those two (same as Python with report_all_methods=False)
  r.best[0] = r.best[1] = -1;
  for (int i = 0; i < M_COUNT; i++) {
    if (isnan(r.d[i])) continue;
    if (r.best[0] < 0 || r.sigma[i] < r.sigma[r.best[0]]) { r.best[1] = r.best[0]; r.best[0] = i; }
    else if (r.best[1] < 0 || r.sigma[i] < r.sigma[r.best[1]]) r.best[1] = i;
  }
  float num = 0, den = 0;
  for (int k = 0; k < 2; k++) {
    int i = r.best[k];
    if (i < 0) continue;
    float var = (r.sigma[i] * r.d[i]) * (r.sigma[i] * r.d[i]);
    if (var > 0) { num += r.d[i] / var; den += 1 / var; }
  }
  r.fused = den > 0 ? num / den : NAN;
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
// Tiny sticky single-target tracker: follow the target closest to where the
// last one was; pick the largest when nothing is locked.
struct Target {
  bool valid = false;
  Box face{};
  bool face_is_guess = false;
  Landmarks lm;
  bool has_person = false;
  Box person{};
  float score = 0;
};

class StickyTracker {
 public:
  float max_jump = 1.5f;   // in face widths
  int max_missed = 8;
  float smooth = 0.5f;     // EMA on box + distance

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
      // Locked target not seen: if nobody else is visible, coast (keep the lock and
      // the last box) for a few frames; otherwise re-lock on the largest face,
      // same as the Python "sticky" mode.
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
    } else {
      const Box &b = cands[best].face;
      box_.x += smooth * (b.x - box_.x); box_.y += smooth * (b.y - box_.y);
      box_.w += smooth * (b.w - box_.w); box_.h += smooth * (b.h - box_.h);
    }
    locked_ = true; missed_ = 0;
    return best;
  }
  float smoothDistance(float d) {
    if (isnan(d)) return dist_;
    dist_ = isnan(dist_) ? d : dist_ + smooth * (d - dist_);
    return dist_;
  }
  const Box &box() const { return box_; }
  bool locked() const { return locked_; }

 private:
  static float cx(const Box &b) { return b.x + b.w / 2; }
  static float cy(const Box &b) { return b.y + b.h / 2; }
  bool locked_ = false;
  int missed_ = 0;
  Box box_{};
  float dist_ = NAN;
};

// ------------------------------------------------------------- controller
struct ControlConfig {
  float kp_yaw = 1.5f, kd_yaw = 0.1f, kp_pitch = 1.5f, kd_pitch = 0.1f;
  float deadband_deg = 2.0f;
  float max_yaw_rate_dps = 45.0f, max_pitch_rate_dps = 30.0f;
  float hold_distance_m = NAN;       // NAN = don't move forward/back
  float kp_distance = 0.4f, max_speed_mps = 1.0f;
};

struct Command { bool valid; float yaw_rate_dps, pitch_rate_dps, forward_mps; };

class AimController {
 public:
  ControlConfig cfg;
  Command update(const Aim *aim, float distance_m, float t_s) {
    Command c{false, 0, 0, 0};
    if (!aim) { have_prev_ = false; return c; }
    float ey = dead(aim->yaw_deg), ep = dead(aim->pitch_deg), dy = 0, dp = 0;
    if (have_prev_ && t_s - pt_ > 1e-3f) { dy = (ey - pey_) / (t_s - pt_); dp = (ep - pep_) / (t_s - pt_); }
    have_prev_ = true; pt_ = t_s; pey_ = ey; pep_ = ep;
    c.valid = true;
    c.yaw_rate_dps = clamp(cfg.kp_yaw * ey + cfg.kd_yaw * dy, cfg.max_yaw_rate_dps);
    c.pitch_rate_dps = clamp(cfg.kp_pitch * ep + cfg.kd_pitch * dp, cfg.max_pitch_rate_dps);
    if (!isnan(cfg.hold_distance_m) && !isnan(distance_m))
      c.forward_mps = clamp(cfg.kp_distance * (distance_m - cfg.hold_distance_m), cfg.max_speed_mps);
    return c;
  }

 private:
  float dead(float v) const {
    if (fabsf(v) <= cfg.deadband_deg) return 0;
    return v > 0 ? v - cfg.deadband_deg : v + cfg.deadband_deg;
  }
  static float clamp(float v, float l) { return v > l ? l : (v < -l ? -l : v); }
  bool have_prev_ = false;
  float pt_ = 0, pey_ = 0, pep_ = 0;
};

}  // namespace aimcore
