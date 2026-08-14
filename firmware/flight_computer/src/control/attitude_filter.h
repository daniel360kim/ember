// Mahony complementary attitude filter.
//
// Integrates gyro rates into a unit quaternion (w, x, y, z) rotating body to
// world, correcting drift with the accelerometer's gravity direction. The
// accel correction is gated on measured magnitude near 1 g, so it drops out
// automatically under boost / high dynamics and the filter falls back to pure
// gyro integration.
//
// Pure C++17 — no Arduino.h (compiled by the native test env).

#pragma once

namespace ctrl {

class MahonyFilter {
public:
  struct Config {
    // 2 * conventional Mahony Kp/Ki (matches the common MahonyAHRS "twoKp"
    // parameterization: kp = 2 * 0.5, ki = 2 * 0.0).
    static constexpr float kDefaultKp = 2.0f * 0.5f;
    static constexpr float kDefaultKi = 2.0f * 0.0f;
    // Accel correction only applies when |accel| is within this band (in g)
    // — i.e. the vehicle is close to static and accel really measures gravity.
    static constexpr float kDefaultAccelGateMinG = 0.9f;
    static constexpr float kDefaultAccelGateMaxG = 1.1f;

    float kp = kDefaultKp;
    float ki = kDefaultKi;
    float accel_gate_min_g = kDefaultAccelGateMinG;
    float accel_gate_max_g = kDefaultAccelGateMaxG;
  };

  MahonyFilter() = default;
  explicit MahonyFilter(const Config& cfg) : cfg_(cfg) {}

  // One filter step. gyro in rad/s, accel in m/s^2 (specific force), dt in s.
  void Update(const float gyro_rps[3], const float accel_mps2[3], float dt);

  // Copies the current attitude estimate (w, x, y, z), always unit norm.
  void quat(float q_out[4]) const;

  // Bias is subtracted from every gyro sample (rad/s). Measure it on the pad.
  void SetGyroBias(const float bias_rps[3]);

  // Overwrite the state (e.g. initial attitude); input is normalized.
  void SetQuat(const float q[4]);

  // Reset to identity attitude and clear the Ki integrator (bias is kept).
  void Reset();

  // ZYX (yaw-pitch-roll) Euler angles in radians, for telemetry/debug only.
  void EulerZYX(float* yaw, float* pitch, float* roll) const;

private:
  Config cfg_{};
  float q_[4] = {1.0f, 0.0f, 0.0f, 0.0f};  // w, x, y, z
  float bias_[3] = {0.0f, 0.0f, 0.0f};
  float integral_[3] = {0.0f, 0.0f, 0.0f};  // Ki accumulator, rad/s
};

}  // namespace ctrl
