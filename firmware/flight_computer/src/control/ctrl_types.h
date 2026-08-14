// Shared controller I/O types. Pure C++17 — no Arduino.h.

#pragma once

namespace ctrl {

// One control tick's worth of estimated state, produced by the estimator.
struct CtrlInput {
  float quat[4];        // attitude, unit quaternion (w, x, y, z), body->world
  float gyro_rps[3];    // body rates, rad/s
  float accel_mps2[3];  // body specific force, m/s^2
  float alt_m;          // altitude AGL, m
  float vz_mps;         // vertical speed, m/s (up positive)
};

// Gimbal deflection command, degrees. See pid_controller.h for the sign
// convention relating deflections to body torques.
struct GimbalCmd {
  float x_deg;
  float y_deg;
};

}  // namespace ctrl
