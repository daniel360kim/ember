// One hobby servo on a hardware-PWM pin. Takes the place of Teensyduino's
// PWMServo, which cuts angles to whole degrees and pulses to steps of 0.47°:
// too coarse for a calibrated linkage. Pulse range and rate are the same, see
// servo_pulse.h.
//
// All that moves a servo goes through Write(), which is where its limits hold.

#pragma once

#include <cstdint>

namespace actuators {

class ServoOutput {
public:
  // Sets the pin up. The servo gets no pulses until the first Write().
  void Attach(uint8_t pin);

  // The angles in degrees, within 0..180, that the servo never goes past. Does
  // not move it: call Write() with where it should stand now.
  void SetLimits(float low_deg, float high_deg) {
    low_deg_ = low_deg;
    high_deg_ = high_deg;
  }

  // Servo angle in degrees, clamped to the limits. Does nothing before Attach(),
  // and leaves the servo where it is if `deg` is NaN.
  void Write(float deg);

  // The angle last written, within the limits.
  float angle_deg() const {
    return angle_deg_;
  }

private:
  static constexpr uint8_t kNoPin = 0xFF;

  uint8_t pin_ = kNoPin;
  float low_deg_ = 0.0f, high_deg_ = 180.0f;
  float angle_deg_ = 0.0f;
};

}  // namespace actuators
