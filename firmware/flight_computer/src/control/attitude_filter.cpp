#include "attitude_filter.h"

#include <cmath>

namespace ctrl {

namespace {
constexpr float kG = 9.80665f;

void Normalize(float q[4]) {
  const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (n > 0.0f) {
    const float inv = 1.0f / n;
    for (int i = 0; i < 4; ++i)
      q[i] *= inv;
  } else {
    q[0] = 1.0f;
    q[1] = q[2] = q[3] = 0.0f;
  }
}
}  // namespace

void MahonyFilter::Update(const float gyro_rps[3], const float accel_mps2[3], float dt) {
  float gx = gyro_rps[0] - bias_[0];
  float gy = gyro_rps[1] - bias_[1];
  float gz = gyro_rps[2] - bias_[2];

  const float ax = accel_mps2[0];
  const float ay = accel_mps2[1];
  const float az = accel_mps2[2];
  const float amag = std::sqrt(ax * ax + ay * ay + az * az);

  // Accel correction only when the magnitude is credibly gravity (~1 g);
  // during boost or tumbling this gate fails and we integrate gyro only.
  if (amag > cfg_.accel_gate_min_g * kG && amag < cfg_.accel_gate_max_g * kG) {
    const float inv = 1.0f / amag;
    const float nx = ax * inv, ny = ay * inv, nz = az * inv;

    // Estimated gravity direction in the body frame from the quaternion.
    const float w = q_[0], x = q_[1], y = q_[2], z = q_[3];
    const float vx = 2.0f * (x * z - w * y);
    const float vy = 2.0f * (w * x + y * z);
    const float vz = w * w - x * x - y * y + z * z;

    // Error = measured x estimated gravity direction (both body frame).
    const float ex = ny * vz - nz * vy;
    const float ey = nz * vx - nx * vz;
    const float ez = nx * vy - ny * vx;

    if (cfg_.ki > 0.0f) {
      integral_[0] += cfg_.ki * ex * dt;
      integral_[1] += cfg_.ki * ey * dt;
      integral_[2] += cfg_.ki * ez * dt;
    }
    gx += cfg_.kp * ex + integral_[0];
    gy += cfg_.kp * ey + integral_[1];
    gz += cfg_.kp * ez + integral_[2];
  }

  // q_dot = 0.5 * q ⊗ (0, gx, gy, gz); first-order integration.
  const float w = q_[0], x = q_[1], y = q_[2], z = q_[3];
  const float half_dt = 0.5f * dt;
  q_[0] += (-x * gx - y * gy - z * gz) * half_dt;
  q_[1] += (w * gx + y * gz - z * gy) * half_dt;
  q_[2] += (w * gy - x * gz + z * gx) * half_dt;
  q_[3] += (w * gz + x * gy - y * gx) * half_dt;
  Normalize(q_);
}

void MahonyFilter::quat(float q_out[4]) const {
  for (int i = 0; i < 4; ++i)
    q_out[i] = q_[i];
}

void MahonyFilter::SetGyroBias(const float bias_rps[3]) {
  for (int i = 0; i < 3; ++i)
    bias_[i] = bias_rps[i];
}

void MahonyFilter::SetQuat(const float q[4]) {
  for (int i = 0; i < 4; ++i)
    q_[i] = q[i];
  Normalize(q_);
}

void MahonyFilter::Reset() {
  q_[0] = 1.0f;
  q_[1] = q_[2] = q_[3] = 0.0f;
  integral_[0] = integral_[1] = integral_[2] = 0.0f;
}

void MahonyFilter::EulerZYX(float* yaw, float* pitch, float* roll) const {
  const float w = q_[0], x = q_[1], y = q_[2], z = q_[3];
  if (yaw != nullptr)
    *yaw = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
  if (pitch != nullptr) {
    float s = 2.0f * (w * y - z * x);
    if (s > 1.0f)
      s = 1.0f;
    if (s < -1.0f)
      s = -1.0f;
    *pitch = std::asin(s);
  }
  if (roll != nullptr)
    *roll = std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
}

}  // namespace ctrl
