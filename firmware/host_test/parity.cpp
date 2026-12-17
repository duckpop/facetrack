// Prints aimcore results for the cases listed on stdin so tests can compare
// them with the Python implementation.
//   line: W H HFOV u v  x1 y1 x2 y2 (face box)  lx ly rx ry (eyes)
//         px1 py1 px2 py2 (person box)  height tilt roll  range
#include <cstdio>
#include "../esp32_face_aim/aimcore.h"
using namespace aimcore;
int main() {
  float W, H, F, u, v, x1, y1, x2, y2, lx, ly, rx, ry, px1, py1, px2, py2, h, tilt, roll, rng;
  DistanceConfig cfg;
  while (scanf("%f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f", &W, &H, &F, &u, &v, &x1, &y1, &x2,
               &y2, &lx, &ly, &rx, &ry, &px1, &py1, &px2, &py2, &h, &tilt, &roll, &rng) == 21) {
    Camera c = Camera::fromFov(W, H, F);
    Aim a = aimAt(c, u, v);
    Box b{x1, y1, x2 - x1, y2 - y1};
    Box p{px1, py1, px2 - px1, py2 - py1};
    Landmarks lm; lm.has_eyes = true; lm.lx = lx; lm.ly = ly; lm.rx = rx; lm.ry = ry;
    CameraPose pose;
    if (h > 0) { pose.valid = true; pose.height_m = h; pose.tilt_down_deg = tilt; pose.roll_deg = roll; }
    Aim fa = aimAt(c, b.x + b.w / 2, b.y + b.h / 2);
    Distances d = estimateDistances(c, &b, false, lm, py2 > py1 ? &p : nullptr, cfg, pose, rng > 0 ? rng : NAN, &fa);
    Camera m = Camera::fromFov(640, 480, 0, 0, 62).forModelInput(192, 192);
    printf("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n", a.yaw_deg, a.pitch_deg, d.d[M_FACE_WIDTH],
           d.d[M_IPD], d.size, d.ground, d.ground_h, d.d[M_RANGE], d.combined, m.fx, m.hfovDeg());
  }
  return 0;
}
