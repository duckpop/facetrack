// Prints aimcore results for the cases listed on stdin so tests can compare
// them with the Python implementation.
//   line: W H HFOV u v  fx1 fy1 fx2 fy2 (face box corners)  lx ly rx ry
#include <cstdio>
#include "../esp32_face_aim/aimcore.h"
using namespace aimcore;
int main() {
  float W, H, F, u, v, x1, y1, x2, y2, lx, ly, rx, ry;
  DistanceConfig cfg;
  while (scanf("%f %f %f %f %f %f %f %f %f %f %f %f %f", &W, &H, &F, &u, &v, &x1, &y1, &x2, &y2, &lx, &ly, &rx, &ry) == 13) {
    Camera c = Camera::fromFov(W, H, F);
    Aim a = aimAt(c, u, v);
    Box b{x1, y1, x2 - x1, y2 - y1};
    Landmarks lm; lm.has_eyes = true; lm.lx = lx; lm.ly = ly; lm.rx = rx; lm.ry = ry;
    Distances d = estimateDistances(c, &b, false, lm, nullptr, cfg);
    Camera m = Camera::fromFov(640, 480, 0, 0, 62).forModelInput(192, 192);
    printf("%.5f %.5f %.5f %.5f %.5f %.5f %.5f\n", a.yaw_deg, a.pitch_deg, d.d[M_FACE_WIDTH], d.d[M_IPD], d.fused,
           m.fx, m.hfovDeg());
  }
  return 0;
}
