// Tests of the helpers in src/actuators/gimbal_math.h. What the mounts do with
// them is in test_mount.

#include <unity.h>

#include <initializer_list>

#include "../../src/actuators/gimbal_math.h"

using namespace actuators;

void setUp() {}
void tearDown() {}

static void test_mount_angle_to_servo_angle() {
  AxisCal cal{};  // center 90, 6 deg/deg, sign +1
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 90.0f, MountToServoDeg(0.0f, cal));
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 90.0f + 5.0f * 6.0f, MountToServoDeg(5.0f, cal));
  cal.center_deg = 100.0f;
  cal.sign = -1.0f;
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 100.0f - 2.0f * 6.0f, MountToServoDeg(2.0f, cal));
}

static void test_servo_angle_back_to_mount_angle() {
  AxisCal cal{};
  cal.center_deg = 100.0f;
  cal.deg_per_deg = 5.0f;
  cal.sign = -1.0f;
  for (const float d : {-5.0f, -1.3f, 0.0f, 4.2f, 12.0f})
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, d, ServoToMountDeg(MountToServoDeg(d, cal), cal));
  // A servo held far out says so.
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, -10.0f, ServoToMountDeg(150.0f, cal));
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
  RUN_TEST(test_mount_angle_to_servo_angle);
  RUN_TEST(test_servo_angle_back_to_mount_angle);
  RUN_TEST(test_slew_limits_rate);
  RUN_TEST(test_slew_symmetric);
  return UNITY_END();
}
