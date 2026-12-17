// Runs one aimcore::AimController over a scripted sequence (stdin) so tests can
// compare it with facetrack/control.py.
//   line: mode has_aim yaw_deg pitch_deg distance(nan ok) t search_dir
#include <cstdio>
#include <cstdlib>
#include "../esp32_face_aim/aimcore.h"
using namespace aimcore;
int main(int argc, char **argv) {
  AimController ctl;
  if (argc > 1) ctl.cfg.vertical = atoi(argv[1]);
  int mode, has, sd; float yaw, pitch, dist, t;
  char dbuf[32];
  while (scanf("%d %d %f %f %31s %f %d", &mode, &has, &yaw, &pitch, dbuf, &t, &sd) == 7) {
    dist = strtof(dbuf, nullptr);
    Aim a{}; a.yaw_deg = yaw; a.pitch_deg = pitch;
    Command c = ctl.update(has ? &a : nullptr, dist, t, mode, sd);
    printf("%d %.6f %.6f %.6f %.6f %d\n", c.valid, c.yaw_rate_dps, c.pitch_rate_dps, c.forward_mps, c.climb_mps,
           c.searching);
  }
  return 0;
}
