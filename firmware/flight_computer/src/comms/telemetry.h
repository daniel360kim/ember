// Telemetry field packing helpers — the lossy float -> wire-integer
// conversions, kept pure so the conventions (quat w >= 0, saturation) are
// unit-tested on native.

#pragma once

#include <cstdint>

#include "protocol.h"

namespace comms {

inline int16_t SaturateI16(float v) {
  if (v > 32767.0f)
    return 32767;
  if (v < -32768.0f)
    return -32768;
  return static_cast<int16_t>(v);
}

// Unit quaternion (w,x,y,z) -> wire q_xyz with the w >= 0 convention.
inline void PackQuat(const float q_wxyz[4], int16_t out_xyz[3]) {
  const float s = (q_wxyz[0] < 0.0f) ? -proto::kQuatScale : proto::kQuatScale;
  out_xyz[0] = SaturateI16(q_wxyz[1] * s);
  out_xyz[1] = SaturateI16(q_wxyz[2] * s);
  out_xyz[2] = SaturateI16(q_wxyz[3] * s);
}

// rad/s -> wire gyro LSB (kGyroLsbDps deg/s per LSB).
inline int16_t PackGyro(float rps) {
  constexpr float kRadToDeg = 57.29578f;
  return SaturateI16(rps * kRadToDeg / proto::kGyroLsbDps);
}

inline int16_t PackCentiDeg(float deg) {
  return SaturateI16(deg * proto::kCenti);
}
// Servo angles are never negative, and here the hundredths are rounded: a raw
// command comes back as it was sent.
inline uint16_t PackServoDeg(float deg) {
  return static_cast<uint16_t>(deg * proto::kCenti + 0.5f);
}
inline int16_t PackDeciMeters(float m) {
  return SaturateI16(m * proto::kDeci);
}
inline uint16_t PackMilliVolts(float v) {
  const float mv = v * 1000.0f;
  return mv <= 0.0f ? 0 : (mv >= 65535.0f ? 65535 : static_cast<uint16_t>(mv));
}

}  // namespace comms
