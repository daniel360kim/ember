// IMU-to-body axis mapping for the rev 1 board (measured 2026-08-14):
//   body X = imu X,  body Y = -imu Y,  body Z = -imu Z
// i.e. the LSM6DSR is rotated 180 deg about the rocket X axis. det = +1, a
// proper rotation, applied identically to accel and gyro (both proper
// vectors). Everything downstream of this remap — filter, detectors,
// telemetry, SD log — is in BODY frame; only this function sees sensor frame.
//
// Pure — no Arduino.h (native-tested in test_telemetry).

#pragma once

#include <cstdint>

namespace drivers {

inline void ImuToBody(float v[3]) {
  v[1] = -v[1];
  v[2] = -v[2];
}

inline int16_t NegateSat(int16_t v) {
  return v == INT16_MIN ? INT16_MAX : static_cast<int16_t>(-v);
}

inline void ImuToBodyRaw(int16_t v[3]) {
  v[1] = NegateSat(v[1]);
  v[2] = NegateSat(v[2]);
}

}  // namespace drivers
