// Generic PID with derivative-on-measurement, integrator clamp (anti-windup)
// and output clamp. Pure C++17 — no Arduino.h.

#pragma once

namespace ctrl {

class Pid {
public:
  struct Config {
    float kp = 0.0f;
    float ki = 0.0f;
    float kd = 0.0f;
    // Symmetric clamps: integrator contribution in [-i_limit, +i_limit],
    // output in [-out_limit, +out_limit].
    float i_limit = 1.0f;
    float out_limit = 1.0f;
  };

  Pid() = default;
  explicit Pid(const Config& cfg) : cfg_(cfg) {}

  // One step: out = kp*e + ∫ki*e - kd * d(measurement)/dt, clamped.
  // Derivative acts on the measurement, so a setpoint step causes no kick.
  float Update(float setpoint, float measurement, float dt);

  // Clears the integrator and derivative history.
  void Reset();

  void SetGains(float kp, float ki, float kd) {
    cfg_.kp = kp;
    cfg_.ki = ki;
    cfg_.kd = kd;
  }
  void SetOutLimit(float out_limit) {
    cfg_.out_limit = out_limit;
  }
  const Config& config() const {
    return cfg_;
  }
  float integrator() const {
    return integral_;
  }

private:
  Config cfg_{};
  float integral_ = 0.0f;
  float prev_measurement_ = 0.0f;
  bool has_prev_ = false;
};

}  // namespace ctrl
