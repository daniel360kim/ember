// Servo angle -> pulse length -> PWM duty. Pure — no Arduino.h; unit-tested on
// native. servo_output.h puts the duty on a pin.

#pragma once

#include <cmath>
#include <cstdint>

#include "gimbal_math.h"

namespace actuators {

// The pulses of Teensyduino's PWMServo, with which the linkage was set up:
// 544 us at 0° to 2400 us at 180°, 50 times a second.
inline constexpr float kServoHz = 50.0f;
inline constexpr float kServoMinUs = 544.0f;
inline constexpr float kServoMaxUs = 2400.0f;

// Duty counts per period, as a number of bits for analogWriteResolution(); the
// core takes no more than 16.
//
// One count is 0.31 us, or 0.030° of servo travel. The pin is coarser: for
// 50 Hz the core (teensy4/pwm.c) divides its 150 MHz bus clock by 64 and counts
// to 46875, on FlexPWM and QuadTimer pins alike, and rounds the duty down to
// one of these 0.43 us. So the servo sees steps of 0.041°, at most 0.06° below
// the angle asked for, which is 0.01° of nozzle behind a 6:1 linkage.
// PWMServo's 12 bits made steps of 0.47°.
inline constexpr int kServoDutyBits = 16;

inline float ServoPulseUs(float deg) {
  return kServoMinUs + (kServoMaxUs - kServoMinUs) * (Clamp(deg, 0.0f, 180.0f) / 180.0f);
}

inline int ServoDuty(float deg) {
  constexpr float kCountsPerUs = (1 << kServoDutyBits) * kServoHz * 1e-6f;
  return static_cast<int>(std::lround(ServoPulseUs(deg) * kCountsPerUs));
}

}  // namespace actuators
