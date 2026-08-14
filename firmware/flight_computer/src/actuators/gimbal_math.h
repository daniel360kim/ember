// Pure gimbal command conditioning: deflection clamp, slew limiting, and the
// gimbal-degree -> servo-angle mapping. No Arduino.h — unit-tested on native.

#pragma once

namespace actuators {

// TVC deflection limit, matches the mechanism (±5°).
inline constexpr float kMaxGimbalDeg = 5.0f;

// Per-axis calibration: servo angle = center + sign * gimbal_deg * gain.
// PLACEHOLDERS — calibrate against the real linkage before flight (a gimbal
// commanded to +2° must move the nozzle +2°; sign convention per
// control/pid_controller.h).
struct AxisCal {
  float center_deg = 90.0f;  // servo angle at zero deflection
  float deg_per_deg = 6.0f;  // servo degrees per gimbal degree (linkage ratio)
  float sign = 1.0f;
};

inline float Clamp(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// Rate-limits deflection changes so a command step can't slam the linkage.
class SlewLimiter {
public:
  explicit SlewLimiter(float max_rate_dps = 200.0f) : max_rate_dps_(max_rate_dps) {}

  float Update(float target_deg, float dt_s) {
    const float max_step = max_rate_dps_ * dt_s;
    const float delta = Clamp(target_deg - current_, -max_step, max_step);
    current_ += delta;
    return current_;
  }

  void Reset(float value = 0.0f) {
    current_ = value;
  }
  float current() const {
    return current_;
  }

private:
  float max_rate_dps_;
  float current_ = 0.0f;
};

// Full conditioning for one axis: clamp to ±kMaxGimbalDeg, then map to a servo
// angle, then clamp to the servo's physical range.
inline float GimbalToServoDeg(float deflection_deg, const AxisCal& cal) {
  const float d = Clamp(deflection_deg, -kMaxGimbalDeg, kMaxGimbalDeg);
  return Clamp(cal.center_deg + cal.sign * d * cal.deg_per_deg, 0.0f, 180.0f);
}

}  // namespace actuators
