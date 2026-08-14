#include "pid.h"

#include <algorithm>

namespace ctrl {

float Pid::Update(float setpoint, float measurement, float dt) {
  const float error = setpoint - measurement;

  integral_ += cfg_.ki * error * dt;
  integral_ = std::clamp(integral_, -cfg_.i_limit, cfg_.i_limit);

  float derivative = 0.0f;
  if (has_prev_ && dt > 0.0f) {
    // Derivative on measurement (negated) — immune to setpoint steps.
    derivative = -(measurement - prev_measurement_) / dt;
  }
  prev_measurement_ = measurement;
  has_prev_ = true;

  const float out = cfg_.kp * error + integral_ + cfg_.kd * derivative;
  return std::clamp(out, -cfg_.out_limit, cfg_.out_limit);
}

void Pid::Reset() {
  integral_ = 0.0f;
  prev_measurement_ = 0.0f;
  has_prev_ = false;
}

}  // namespace ctrl
