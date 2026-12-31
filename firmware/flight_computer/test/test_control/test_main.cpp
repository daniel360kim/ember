// Attitude filter, PID, and PID controller tests (pio test -e native).

#include <unity.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>

#include "../../src/control/attitude_filter.h"
#include "../../src/control/pid.h"
#include "../../src/control/pid_controller.h"

using ctrl::CtrlInput;
using ctrl::GimbalCmd;
using ctrl::MahonyFilter;
using ctrl::Pid;
using ctrl::PidController;

void setUp() {}
void tearDown() {}

static constexpr float kPi = 3.14159265358979f;
static constexpr float kG = 9.80665f;

// Returns cos(angle between body +Z and world +Z) for a body->world quat.
static float UpAlignment(const float q[4]) {
  return q[0] * q[0] - q[1] * q[1] - q[2] * q[2] + q[3] * q[3];
}

static void QuatAboutX(float half_angle_rad_x2, float q[4]) {
  q[0] = std::cos(half_angle_rad_x2 / 2.0f);
  q[1] = std::sin(half_angle_rad_x2 / 2.0f);
  q[2] = 0.0f;
  q[3] = 0.0f;
}

// --- Mahony filter --------------------------------------------------------

static void test_mahony_converges_from_tilt() {
  MahonyFilter f;
  float q0[4];
  QuatAboutX(20.0f * kPi / 180.0f, q0);  // start 20 deg off vertical
  f.SetQuat(q0);

  const float gyro[3] = {0.0f, 0.0f, 0.0f};
  const float accel[3] = {0.0f, 0.0f, kG};  // truth: level, gravity only
  const float dt = 0.005f;
  for (int i = 0; i < 1000; ++i)  // 5 s
    f.Update(gyro, accel, dt);

  float q[4];
  f.quat(q);
  // Within 2 deg of level after 5 s.
  TEST_ASSERT_TRUE(UpAlignment(q) > std::cos(2.0f * kPi / 180.0f));
}

static void test_mahony_norm_stays_unit() {
  MahonyFilter f;
  const float dt = 0.001f;
  for (int i = 0; i < 10000; ++i) {
    // Wobbling rates plus an accel that is sometimes inside the 1 g gate.
    const float t = static_cast<float>(i) * dt;
    const float gyro[3] = {2.0f * std::sin(3.0f * t), 1.5f * std::cos(2.0f * t), 0.7f};
    const float accel[3] = {std::sin(t), 0.5f, kG * (0.8f + 0.4f * std::fabs(std::sin(5.0f * t)))};
    f.Update(gyro, accel, dt);
    float q[4];
    f.quat(q);
    const double n2 = static_cast<double>(q[0]) * q[0] + static_cast<double>(q[1]) * q[1] +
                      static_cast<double>(q[2]) * q[2] + static_cast<double>(q[3]) * q[3];
    TEST_ASSERT_TRUE_MESSAGE(std::fabs(n2 - 1.0) < 1e-6, "quaternion norm drifted");
  }
}

static void test_mahony_pure_gyro_integration() {
  MahonyFilter f;
  // Constant 90 deg/s about body Z for 1 s; accel = 0 fails the 1 g gate, so
  // this is pure gyro integration.
  const float gyro[3] = {0.0f, 0.0f, kPi / 2.0f};
  const float accel[3] = {0.0f, 0.0f, 0.0f};
  const float dt = 0.001f;
  for (int i = 0; i < 1000; ++i)
    f.Update(gyro, accel, dt);

  float yaw, pitch, roll;
  f.EulerZYX(&yaw, &pitch, &roll);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, kPi / 2.0f, yaw);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.0f, pitch);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.0f, roll);

  float q[4];
  f.quat(q);
  const float c = std::cos(kPi / 4.0f), s = std::sin(kPi / 4.0f);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, c, q[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, s, q[3]);
}

static void test_mahony_accel_gated_out_when_not_1g() {
  MahonyFilter f;
  float q0[4];
  QuatAboutX(20.0f * kPi / 180.0f, q0);
  f.SetQuat(q0);

  const float gyro[3] = {0.0f, 0.0f, 0.0f};
  const float boost[3] = {0.0f, 0.0f, 5.0f * kG};  // boost: way over 1.1 g
  const float weak[3] = {0.0f, 0.0f, 0.5f * kG};   // freefall-ish: under 0.9 g
  for (int i = 0; i < 500; ++i)
    f.Update(gyro, boost, 0.001f);
  for (int i = 0; i < 500; ++i)
    f.Update(gyro, weak, 0.001f);

  float q[4];
  f.quat(q);
  // No correction happened: still tilted 20 deg.
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, q0[0], q[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, q0[1], q[1]);
}

static void test_mahony_gyro_bias_subtracted() {
  MahonyFilter f;
  const float bias[3] = {0.05f, -0.03f, 0.02f};
  f.SetGyroBias(bias);
  const float accel[3] = {0.0f, 0.0f, 0.0f};  // gate accel out
  for (int i = 0; i < 2000; ++i)
    f.Update(bias, accel, 0.001f);  // gyro reads exactly the bias

  float q[4];
  f.quat(q);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, q[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, q[1]);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, q[2]);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, q[3]);
}

// --- Generic PID ----------------------------------------------------------

static Pid MakePid(float kp, float ki, float kd, float i_limit, float out_limit) {
  Pid::Config c;
  c.kp = kp;
  c.ki = ki;
  c.kd = kd;
  c.i_limit = i_limit;
  c.out_limit = out_limit;
  return Pid(c);
}

static void test_pid_proportional_step() {
  Pid pid = MakePid(2.0f, 0.0f, 0.0f, 10.0f, 100.0f);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 2.0f, pid.Update(1.0f, 0.0f, 0.01f));
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, -6.0f, pid.Update(-3.0f, 0.0f, 0.01f));
}

static void test_pid_output_clamp() {
  Pid pid = MakePid(100.0f, 0.0f, 0.0f, 10.0f, 5.0f);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 5.0f, pid.Update(1.0f, 0.0f, 0.01f));
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, -5.0f, pid.Update(-1.0f, 0.0f, 0.01f));
}

static void test_pid_anti_windup() {
  Pid pid = MakePid(0.0f, 10.0f, 0.0f, 1.0f, 100.0f);
  // Persistent error: integrator must stop at the clamp, not keep growing.
  for (int i = 0; i < 100; ++i)
    pid.Update(1.0f, 0.0f, 0.1f);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, pid.integrator());
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, pid.Update(1.0f, 0.0f, 0.1f));
  // And unwinds promptly once the error reverses.
  float out = 0.0f;
  for (int i = 0; i < 3; ++i)
    out = pid.Update(-1.0f, 0.0f, 0.1f);
  TEST_ASSERT_TRUE(out < 0.0f);
}

static void test_pid_derivative_on_measurement() {
  Pid pid = MakePid(0.0f, 0.0f, 1.0f, 10.0f, 100.0f);
  pid.Update(0.0f, 0.0f, 0.1f);  // prime derivative history
  // Setpoint step with measurement unchanged: NO derivative kick.
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, pid.Update(10.0f, 0.0f, 0.1f));
  // Measurement step: derivative responds (negative, opposing the rise).
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, -10.0f, pid.Update(10.0f, 1.0f, 0.1f));
}

static void test_pid_reset() {
  Pid pid = MakePid(1.0f, 10.0f, 1.0f, 5.0f, 100.0f);
  for (int i = 0; i < 10; ++i)
    pid.Update(1.0f, 0.5f, 0.1f);
  pid.Reset();
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, pid.integrator());
  // First post-reset update: P-term only (no stale derivative history).
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 1.0f + 10.0f * 1.0f * 0.1f, pid.Update(1.0f, 0.0f, 0.1f));
}

// --- PidController --------------------------------------------------------

static CtrlInput MakeInput(const float q[4]) {
  CtrlInput in{};
  for (int i = 0; i < 4; ++i)
    in.quat[i] = q[i];
  return in;
}

static void test_pid_controller_zero_error_zero_command() {
  PidController c;
  const float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  const GimbalCmd cmd = c.Update(MakeInput(q), 0.01f);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, cmd.x_deg);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, cmd.y_deg);
}

static void test_pid_controller_tilt_sign_convention() {
  // Positive tilt about body X must command negative y_deg (torque about -X)
  // and leave x_deg at zero — see pid_controller.h.
  PidController cx;
  float qx[4];
  QuatAboutX(10.0f * kPi / 180.0f, qx);
  GimbalCmd cmd = cx.Update(MakeInput(qx), 0.01f);
  TEST_ASSERT_TRUE(cmd.y_deg < -0.1f);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.0f, cmd.x_deg);

  // Positive tilt about body Y: negative x_deg, zero y_deg.
  PidController cy;
  const float half = 5.0f * kPi / 180.0f;
  const float qy[4] = {std::cos(half), 0.0f, std::sin(half), 0.0f};
  cmd = cy.Update(MakeInput(qy), 0.01f);
  TEST_ASSERT_TRUE(cmd.x_deg < -0.1f);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.0f, cmd.y_deg);

  // q and -q are the same rotation and must yield the same command.
  PidController cn;
  const float qneg[4] = {-qx[0], -qx[1], -qx[2], -qx[3]};
  const GimbalCmd cmd_neg = cn.Update(MakeInput(qneg), 0.01f);
  PidController cp;
  const GimbalCmd cmd_pos = cp.Update(MakeInput(qx), 0.01f);
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, cmd_pos.y_deg, cmd_neg.y_deg);
}

static void test_pid_controller_opposes_tilt_at_any_roll() {
  // One gimbaled motor cannot stop the rocket rolling, so the correction must stay right after
  // it has rolled. Attitude: rolled by `roll` about its long axis, then tilted 3 deg about the
  // horizontal world direction `about`.
  const float half_tilt = 1.5f * kPi / 180.0f;
  for (int roll_deg = -180; roll_deg <= 180; roll_deg += 15) {
    for (int about_deg = 0; about_deg < 360; about_deg += 45) {
      const float half_roll = 0.5f * static_cast<float>(roll_deg) * kPi / 180.0f;
      const float about = static_cast<float>(about_deg) * kPi / 180.0f;
      const float ct = std::cos(half_tilt), st = std::sin(half_tilt);
      const float cr = std::cos(half_roll), sr = std::sin(half_roll);
      const float q[4] = {ct * cr,
                          st * (std::cos(about) * cr + std::sin(about) * sr),
                          st * (std::sin(about) * cr - std::cos(about) * sr),
                          ct * sr};
      PidController c;
      c.SetGains(0, 1.0f, 0.0f, 0.0f);
      c.SetGains(1, 1.0f, 0.0f, 0.0f);
      const GimbalCmd cmd = c.Update(MakeInput(q), 0.001f);
      // Torque in body axes (+y_deg gives +X, +x_deg gives +Y), turned back by the roll.
      const float roll = 2.0f * half_roll;
      const float torque_x = std::cos(roll) * cmd.y_deg - std::sin(roll) * cmd.x_deg;
      const float torque_y = std::sin(roll) * cmd.y_deg + std::cos(roll) * cmd.x_deg;
      // 3 deg of tilt at unit gain: 3 deg of gimbal, exactly against the tilt.
      TEST_ASSERT_FLOAT_WITHIN(0.02f, -3.0f * std::cos(about), torque_x);
      TEST_ASSERT_FLOAT_WITHIN(0.02f, -3.0f * std::sin(about), torque_y);
    }
  }
}

static void test_pid_controller_output_clamped_to_gimbal_range() {
  PidController c;
  float q[4];
  QuatAboutX(30.0f * kPi / 180.0f, q);  // huge tilt: unclamped P alone ~24 deg
  const GimbalCmd cmd = c.Update(MakeInput(q), 0.01f);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, -5.0f, cmd.y_deg);
  TEST_ASSERT_TRUE(std::fabs(cmd.x_deg) <= 5.0f);
}

static void test_pid_controller_limit_follows_the_mount() {
  PidController c;
  c.SetGains(0, 1.0f, 0.0f, 0.0f);
  c.SetGains(1, 1.0f, 0.0f, 0.0f);
  const float half = 15.0f * kPi / 180.0f;  // 30 deg, of which sin(30) counts: 28.6 deg
  const float s = std::sin(half) * std::sqrt(0.5f);
  const float q[4] = {std::cos(half), s, s, 0.0f};
  for (const float limit : {8.0f, 1.5f, 15.0f}) {
    c.SetLimit(limit);
    c.Reset();
    // Per axis: a polar mount cuts its circle out of this square itself.
    const GimbalCmd cmd = c.Update(MakeInput(q), 0.01f);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, -limit, cmd.x_deg);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, -limit, cmd.y_deg);
  }
  // Below the limit nothing changes, and neither do the gains.
  float kp, ki, kd;
  c.GetGains(0, &kp, &ki, &kd);
  TEST_ASSERT_EQUAL_FLOAT(1.0f, kp);
  c.SetLimit(100.0f);
  c.Reset();
  TEST_ASSERT_FLOAT_WITHIN(0.01f, -20.26f, c.Update(MakeInput(q), 0.01f).x_deg);
}

static void test_pid_controller_gain_roundtrip() {
  PidController c;
  c.SetGains(0, 1.5f, 0.25f, 0.35f);
  float kp, ki, kd;
  c.GetGains(0, &kp, &ki, &kd);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.5f, kp);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.25f, ki);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.35f, kd);
  // Other axis keeps its defaults.
  c.GetGains(1, &kp, &ki, &kd);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, PidController::kDefaultKp, kp);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, PidController::kDefaultKi, ki);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, PidController::kDefaultKd, kd);
  // Out-of-range axis reads back zeros and is ignored on set.
  c.SetGains(2, 9.0f, 9.0f, 9.0f);
  c.GetGains(2, &kp, &ki, &kd);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, kp);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, ki);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, kd);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_mahony_converges_from_tilt);
  RUN_TEST(test_mahony_norm_stays_unit);
  RUN_TEST(test_mahony_pure_gyro_integration);
  RUN_TEST(test_mahony_accel_gated_out_when_not_1g);
  RUN_TEST(test_mahony_gyro_bias_subtracted);
  RUN_TEST(test_pid_proportional_step);
  RUN_TEST(test_pid_output_clamp);
  RUN_TEST(test_pid_anti_windup);
  RUN_TEST(test_pid_derivative_on_measurement);
  RUN_TEST(test_pid_reset);
  RUN_TEST(test_pid_controller_zero_error_zero_command);
  RUN_TEST(test_pid_controller_tilt_sign_convention);
  RUN_TEST(test_pid_controller_opposes_tilt_at_any_roll);
  RUN_TEST(test_pid_controller_output_clamped_to_gimbal_range);
  RUN_TEST(test_pid_controller_limit_follows_the_mount);
  RUN_TEST(test_pid_controller_gain_roundtrip);
  return UNITY_END();
}
