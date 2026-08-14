// Gimbal command-conditioning tests (pure math from src/actuators/gimbal_math.h).

#include <unity.h>

#include "../../src/actuators/gimbal_math.h"

using namespace actuators;

void setUp() {}
void tearDown() {}

static void test_clamp_to_gimbal_limit() {
  AxisCal cal{};  // center 90, 6 deg/deg, sign +1
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 90.0f, GimbalToServoDeg(0.0f, cal));
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 90.0f + 5.0f * 6.0f, GimbalToServoDeg(10.0f, cal));
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 90.0f - 5.0f * 6.0f, GimbalToServoDeg(-99.0f, cal));
}

static void test_sign_and_center() {
  AxisCal cal{};
  cal.center_deg = 100.0f;
  cal.sign = -1.0f;
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 100.0f - 2.0f * 6.0f, GimbalToServoDeg(2.0f, cal));
}

static void test_servo_range_clamp() {
  AxisCal cal{};
  cal.center_deg = 170.0f;
  cal.deg_per_deg = 20.0f;
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 180.0f, GimbalToServoDeg(5.0f, cal));
  cal.center_deg = 10.0f;
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 0.0f, GimbalToServoDeg(-5.0f, cal));
}

static void test_slew_limits_rate() {
  SlewLimiter s(100.0f);  // 100 deg/s
  // 10 ms step toward +5: max movement 1 deg per tick.
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 1.0f, s.Update(5.0f, 0.01f));
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 2.0f, s.Update(5.0f, 0.01f));
  // Small target changes pass through unmodified.
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 2.5f, s.Update(2.5f, 0.01f));
  // Reset snaps.
  s.Reset();
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, s.current());
}

static void test_slew_symmetric() {
  SlewLimiter s(200.0f);
  s.Update(-5.0f, 0.01f);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, -2.0f, s.current());
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_clamp_to_gimbal_limit);
  RUN_TEST(test_sign_and_center);
  RUN_TEST(test_servo_range_clamp);
  RUN_TEST(test_slew_limits_rate);
  RUN_TEST(test_slew_symmetric);
  return UNITY_END();
}
