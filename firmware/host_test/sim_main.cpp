// Runs the real ESP32 sketch on a desktop against a fake Grove module.
// Reads scripted frames from stdin, one per line:
//   B x y w h score target [x y w h score target ...]   (centre-based boxes)
//   K bx by bw bh score  nx ny ns  lx ly ls  rx ry rs     (one pose detection)
//   S <serial command text>                               (USB serial input)
//   E                                                     (empty frame)
//   M <hex bytes>                                         (MAVLink bytes from the flight controller,
//                                                          then an empty frame)
// Writes the sketch's USB output to stdout and MAVLink bytes to mav.bin.
#include <cstring>
#include <iostream>
#include <sstream>
#include "Arduino.h"
#include "Wire.h"
uint32_t g_millis = 0;
HardwareSerial Serial(0);
#include "../esp32_face_aim/esp32_face_aim.ino"

int main() {
  setup();
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream ss(line);
    std::string tag; ss >> tag;
    AI.next_boxes.clear(); AI.next_kps.clear();
    if (tag == "S") { Serial.in += line.substr(2) + "\n"; }
#if USE_MAVLINK
    else if (tag == "M") {
      std::string hex; ss >> hex;
      for (size_t i = 0; i + 1 < hex.size(); i += 2) FC.in += (char)std::stoi(hex.substr(i, 2), nullptr, 16);
    }
#endif
    else if (tag == "B") {
      int x, y, w, h, s, t;
      while (ss >> x >> y >> w >> h >> s >> t)
        AI.next_boxes.push_back(boxes_t{(uint16_t)x, (uint16_t)y, (uint16_t)w, (uint16_t)h, (uint8_t)s, (uint8_t)t});
    } else if (tag == "K") {
      keypoints_t k{}; int v[14];
      for (int i = 0; i < 14; i++) ss >> v[i];
      k.box = boxes_t{(uint16_t)v[0], (uint16_t)v[1], (uint16_t)v[2], (uint16_t)v[3], (uint8_t)v[4], 0};
      for (int p = 0; p < 3; p++)
        k.points.push_back(point_t{(uint16_t)v[5 + 3 * p], (uint16_t)v[6 + 3 * p], 0, (uint8_t)v[7 + 3 * p], (uint8_t)p});
      AI.next_kps.push_back(k);
    }
    loop();
    g_millis += 100;
  }
#if USE_MAVLINK
  FILE *f = fopen("mav.bin", "wb");
  fwrite(FC.out.data(), 1, FC.out.size(), f);
  fclose(f);
#endif
  return 0;
}
