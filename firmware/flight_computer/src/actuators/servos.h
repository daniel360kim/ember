// Servo actuators. Safety-critical — read .claude/docs/safety.md first.
//
// DeployServo holds the parachute; STOWED is the safe state and is commanded
// on attach. Release() checks its precondition immediately before the write —
// callers must pass the check itself, never a cached result.
//
// GimbalServos drive the 2-axis TVC linkage on J6/J7. Commands are clamped to
// ±5° and slew-limited; Center() is the safe state.

#pragma once

#include <Arduino.h>
#include <PWMServo.h>

#include "gimbal_math.h"
#include "pins.h"

namespace actuators {

class DeployServo {
public:
  using Precondition = bool (*)();

  // Attaches and immediately commands STOWED (safety.md: stowed on boot).
  void Begin();

  // Commands the release angle iff precondition() returns true at the moment
  // of the call. Returns whether the release was actually commanded.
  bool Release(Precondition precondition);

  // Always allowed — stowed is the safe state.
  void Stow();

  // Ground-test only: arbitrary angle (servo degrees). Caller gates this on
  // disarmed + on-ground (command layer enforces).
  void TestAngle(int deg);

  bool released() const {
    return released_;
  }

private:
  PWMServo servo_;
  bool released_ = false;
};

class GimbalServos {
public:
  // Attaches both axes and centers them.
  void Begin();

  // Clamp + slew-limit + calibration mapping, then write both servos.
  // dt_s is the time since the previous call (for the slew limiter).
  void SetDeflection(float x_deg, float y_deg, float dt_s);

  // Immediate center (also resets the slew limiters). Safe state.
  void Center();

  float x_deg() const {
    return slew_x_.current();
  }
  float y_deg() const {
    return slew_y_.current();
  }

private:
  PWMServo x_, y_;
  AxisCal cal_x_{}, cal_y_{};
  SlewLimiter slew_x_{}, slew_y_{};
};

}  // namespace actuators
