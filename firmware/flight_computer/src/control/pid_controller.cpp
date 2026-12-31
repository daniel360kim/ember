#include "pid_controller.h"

#include <algorithm>

namespace ctrl {

namespace {
constexpr float kRadToDeg = 57.29577951308232f;

Pid::Config DefaultAxisConfig() {
  Pid::Config c;
  c.kp = PidController::kDefaultKp;
  c.ki = PidController::kDefaultKi;
  c.kd = PidController::kDefaultKd;
  c.i_limit = PidController::kDefaultILimitDeg;
  c.out_limit = PidController::kGimbalLimitDeg;
  return c;
}
}  // namespace

PidController::PidController() : pid_x_(DefaultAxisConfig()), pid_y_(DefaultAxisConfig()) {}

GimbalCmd PidController::Update(const CtrlInput& in, float dt) {
  // Tilt of body Z away from world Z as a rotation vector in BODY axes: world up seen from the
  // body, crossed with body Z. Do not shorten this to (2x, 2y). That is only right at zero
  // roll; after rolling by r it points r/2 the wrong way, and nothing on board stops the roll.
  // Products of two components, so q and -q give the same result.
  const float w = in.quat[0], x = in.quat[1], y = in.quat[2], z = in.quat[3];
  const float tilt_x_deg = 2.0f * (w * x + y * z) * kRadToDeg;  // rotation about body X
  const float tilt_y_deg = 2.0f * (w * y - x * z) * kRadToDeg;  // rotation about body Y

  // Setpoint 0 (vertical). Gimbal X corrects tilt about body Y and vice
  // versa — see the sign convention in the header.
  GimbalCmd cmd;
  cmd.x_deg = pid_x_.Update(0.0f, tilt_y_deg, dt);
  cmd.y_deg = pid_y_.Update(0.0f, tilt_x_deg, dt);
  cmd.x_deg = std::clamp(cmd.x_deg, -limit_deg_, limit_deg_);
  cmd.y_deg = std::clamp(cmd.y_deg, -limit_deg_, limit_deg_);
  return cmd;
}

void PidController::Reset() {
  pid_x_.Reset();
  pid_y_.Reset();
}

void PidController::SetLimit(float limit_deg) {
  limit_deg_ = limit_deg;
  pid_x_.SetOutLimit(limit_deg);
  pid_y_.SetOutLimit(limit_deg);
}

void PidController::SetGains(int axis, float kp, float ki, float kd) {
  if (axis == 0) {
    pid_x_.SetGains(kp, ki, kd);
  } else if (axis == 1) {
    pid_y_.SetGains(kp, ki, kd);
  }
}

void PidController::GetGains(int axis, float* kp, float* ki, float* kd) const {
  const Pid* pid = (axis == 0) ? &pid_x_ : (axis == 1) ? &pid_y_ : nullptr;
  const float p = pid ? pid->config().kp : 0.0f;
  const float i = pid ? pid->config().ki : 0.0f;
  const float d = pid ? pid->config().kd : 0.0f;
  if (kp != nullptr)
    *kp = p;
  if (ki != nullptr)
    *ki = i;
  if (kd != nullptr)
    *kd = d;
}

}  // namespace ctrl
