// Fake Grove Vision AI V2 driver: returns whatever the test harness queued.
#pragma once
#include <vector>
#include "Arduino.h"
#define CMD_OK 0
#define CMD_ETIMEDOUT 3
typedef struct { uint16_t x, y, w, h; uint8_t score, target; } boxes_t;
typedef struct { uint16_t x, y, z; uint8_t score, target; } point_t;
typedef struct { boxes_t box; std::vector<point_t> points; } keypoints_t;
typedef struct { uint16_t prepocess, inference, postprocess; } perf_t;
class SSCMA {
 public:
  std::vector<boxes_t> next_boxes;
  std::vector<keypoints_t> next_kps;
  bool begin() { return true; }
  int invoke(int = 1, bool = 0, bool = 0) { _b = next_boxes; _k = next_kps; return CMD_OK; }
  std::vector<boxes_t> &boxes() { return _b; }
  std::vector<keypoints_t> &keypoints() { return _k; }
  perf_t &perf() { return _p; }
 private:
  std::vector<boxes_t> _b;
  std::vector<keypoints_t> _k;
  perf_t _p{8, 40, 1};
};
