// Pure helpers for driving a servo behind a linkage: clamp, slew limiting, and
// the mapping between the servo's angle and that of what it moves. No Arduino.h
// — unit-tested on native. What a mount makes of its two servos is in mount.h.

#pragma once

namespace actuators {

// TVC deflection limit on each axis (±5°) of an XY mount, unless the ground
// station has set another one (CMD_MOUNT_SET).
inline constexpr float kMaxGimbalDeg = 5.0f;

// Calibration of J6 or J7: servo angle = center + sign * angle * ratio, where
// the angle is the one of the mount that this servo sets: x or y of an XY mount,
// the plane or the tilt of a polar one.
// The numbers here are only DEFAULTS, for a board whose EEPROM holds nothing
// for the servo (DefaultCal() in servos.h). Calibrate against the real linkage
// before flight: a nozzle commanded to +2° must move +2°; sign convention per
// control/pid_controller.h.
struct AxisCal {
  float center_deg = 90.0f;  // servo angle at angle 0 of the mount
  float deg_per_deg = 6.0f;  // servo degrees per degree of the mount (linkage ratio)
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

// Where the servo has to stand for an angle of the mount. Not clamped to the
// limits of the servo.
inline float MountToServoDeg(float mount_deg, const AxisCal& cal) {
  return cal.center_deg + cal.sign * mount_deg * cal.deg_per_deg;
}

// The angle of the mount at which the servo stands at `servo_deg`.
inline float ServoToMountDeg(float servo_deg, const AxisCal& cal) {
  return (servo_deg - cal.center_deg) / (cal.sign * cal.deg_per_deg);
}

}  // namespace actuators
