#include "bmp388_compensate.h"

#include <cmath>

namespace bmp388 {

namespace {

inline uint16_t U16le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}
inline int16_t S16le(const uint8_t* p) {
  return static_cast<int16_t>(U16le(p));
}
inline int8_t S8(uint8_t v) {
  return static_cast<int8_t>(v);
}

constexpr float Pow2(int n) {
  float v = 1.0f;
  for (int i = 0; i < (n < 0 ? -n : n); ++i)
    v *= 2.0f;
  return n < 0 ? 1.0f / v : v;
}

}  // namespace

Calib ParseCalib(const uint8_t t[kTrimLen]) {
  Calib c{};
  c.par_t1 = static_cast<float>(U16le(t + 0)) * Pow2(8);
  c.par_t2 = static_cast<float>(U16le(t + 2)) / Pow2(30);
  c.par_t3 = static_cast<float>(S8(t[4])) / Pow2(48);
  c.par_p1 = (static_cast<float>(S16le(t + 5)) - Pow2(14)) / Pow2(20);
  c.par_p2 = (static_cast<float>(S16le(t + 7)) - Pow2(14)) / Pow2(29);
  c.par_p3 = static_cast<float>(S8(t[9])) / Pow2(32);
  c.par_p4 = static_cast<float>(S8(t[10])) / Pow2(37);
  c.par_p5 = static_cast<float>(U16le(t + 11)) * Pow2(3);
  c.par_p6 = static_cast<float>(U16le(t + 13)) / Pow2(6);
  c.par_p7 = static_cast<float>(S8(t[15])) / Pow2(8);
  c.par_p8 = static_cast<float>(S8(t[16])) / Pow2(15);
  c.par_p9 = static_cast<float>(S16le(t + 17)) / Pow2(48);
  c.par_p10 = static_cast<float>(S8(t[19])) / Pow2(48);
  c.par_p11 = static_cast<float>(S8(t[20])) / (Pow2(33) * Pow2(32));  // 2^65
  return c;
}

float CompensateTemperature(uint32_t raw_temp, const Calib& c) {
  const float pd1 = static_cast<float>(raw_temp) - c.par_t1;
  const float pd2 = pd1 * c.par_t2;
  return pd2 + pd1 * pd1 * c.par_t3;
}

float CompensatePressure(uint32_t raw_press, float t_lin, const Calib& c) {
  const float up = static_cast<float>(raw_press);
  const float t2 = t_lin * t_lin;
  const float t3 = t2 * t_lin;
  const float out1 = c.par_p5 + c.par_p6 * t_lin + c.par_p7 * t2 + c.par_p8 * t3;
  const float out2 = up * (c.par_p1 + c.par_p2 * t_lin + c.par_p3 * t2 + c.par_p4 * t3);
  const float out3 = up * up * (c.par_p9 + c.par_p10 * t_lin) + up * up * up * c.par_p11;
  return out1 + out2 + out3;
}

float PressureToAltitude(float pressure_pa, float ref_pa) {
  return 44330.0f * (1.0f - std::pow(pressure_pa / ref_pa, 0.1902949f));
}

}  // namespace bmp388
