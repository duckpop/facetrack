// Minimal Arduino API stub so the sketch can be compiled and run on a desktop.
#pragma once
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

#define SERIAL_8N1 0
extern uint32_t g_millis;
inline uint32_t millis() { return g_millis; }

class String {
 public:
  std::string s;
  String() {}
  String(const char *c) : s(c) {}
  String(const std::string &c) : s(c) {}
  String &operator+=(char c) { s += c; return *this; }
  bool operator==(const char *o) const { return s == o; }
  void trim() {
    size_t a = s.find_first_not_of(" \r\t"), b = s.find_last_not_of(" \r\t");
    s = a == std::string::npos ? "" : s.substr(a, b - a + 1);
  }
  bool startsWith(const char *p) const { return s.rfind(p, 0) == 0; }
  void toUpperCase() { for (auto &ch : s) ch = (char)toupper((unsigned char)ch); }
  String substring(size_t i) const { return String(s.substr(i)); }
  float toFloat() const { return (float)atof(s.c_str()); }
};

class HardwareSerial {
 public:
  explicit HardwareSerial(int n = 0) : num(n) {}
  int num;
  std::string in;           // bytes "received"
  std::vector<uint8_t> out; // bytes "sent"
  void begin(unsigned long, int = 0, int = -1, int = -1) {}
  int available() { return (int)in.size(); }
  int read() { if (in.empty()) return -1; int c = (uint8_t)in[0]; in.erase(0, 1); return c; }
  size_t write(const uint8_t *b, size_t n) {
    if (num == 0) fwrite(b, 1, n, stdout); else out.insert(out.end(), b, b + n);
    return n;
  }
  void print(const char *c) { write((const uint8_t *)c, strlen(c)); }
  void print(char c) { write((const uint8_t *)&c, 1); }
  void println(const char *c) { print(c); print('\n'); }
  int printf(const char *fmt, ...) {
    char buf[1024];
    va_list ap; va_start(ap, fmt); int n = vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    write((const uint8_t *)buf, strlen(buf));
    return n;
  }
};
extern HardwareSerial Serial;
