// PID attitude controller for the TVC gimbal.
//
// The target attitude is vertical: body +Z aligned with world +Z. From the
// (body->world) attitude quaternion the controller extracts the tilt vector —
// tilt_x = 2*(w*x + y*z), tilt_y = 2*(w*y - x*z) radians, the rotations about
// body X/Y separating body Z from world Z, right at any roll angle — and runs
// one PID per axis.
//
// Sign convention (asserted in test_control):
//   - A positive gimbal x_deg deflection produces a positive torque about
//     body +Y; a positive y_deg deflection produces a positive torque about
//     body +X.
//   - Therefore a positive tilt about body X commands NEGATIVE y_deg, and a
//     positive tilt about body Y commands NEGATIVE x_deg — torque opposing
//     the tilt.
//   - Gain axis 0 = gimbal X, axis 1 = gimbal Y (matches proto::CmdPidSet).
//
// Commands are clamped to ± the limit of the nozzle mount on each axis. A polar
// mount then cuts them to its circle (actuators/mount.h).
//
// Pure C++17 — no Arduino.h (compiled by the native test env).

#pragma once

#include "controller.h"
#include "ctrl_types.h"
#include "pid.h"

namespace ctrl {

class PidController : public Controller {
public:
  static constexpr float kGimbalLimitDeg = 5.0f;  // default, see SetLimit()

  // Default gains, deg gimbal per deg tilt. PLACEHOLDERS — conservative
  // bench-start values, to be tuned in simulation / on the stand via
  // CMD_PID_SET before flight.
  static constexpr float kDefaultKp = 0.8f;
  static constexpr float kDefaultKi = 0.1f;
  static constexpr float kDefaultKd = 0.15f;
  // Integrator contribution clamp, deg — small so windup can never pin the
  // gimbal on its stop.
  static constexpr float kDefaultILimitDeg = 2.0f;

  PidController();

  GimbalCmd Update(const CtrlInput& in, float dt) override;
  void Reset() override;

  // axis: 0 = gimbal X, 1 = gimbal Y (proto::CmdPidSet.axis). Out-of-range
  // axis values are ignored / return zeros.
  void SetGains(int axis, float kp, float ki, float kd);
  void GetGains(int axis, float* kp, float* ki, float* kd) const;

  // The most that Update() commands on either axis, deg. Comes with the mount.
  void SetLimit(float limit_deg);

private:
  float limit_deg_ = kGimbalLimitDeg;
  Pid pid_x_;  // drives x_deg from tilt about body Y
  Pid pid_y_;  // drives y_deg from tilt about body X
};

}  // namespace ctrl
