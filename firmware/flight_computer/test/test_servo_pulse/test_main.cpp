// Servo angle -> PWM duty tests (src/actuators/servo_pulse.h).

#include <unity.h>

#include "../../src/actuators/servo_pulse.h"

using namespace actuators;

void setUp() {}
void tearDown() {}

namespace {

// The pulse that teensy4/pwm.c makes of a duty: at 50 Hz it counts its 150 MHz
// bus clock, divided by 64, to 46875, and rounds the duty down to a count.
float PulseOnBoardUs(int duty) {
  const uint32_t counts = (static_cast<uint32_t>(duty) * 46875u) >> kServoDutyBits;
  return counts * 64.0f / 150.0f;
}

}  // namespace

static void test_pulse_range_of_pwmservo() {
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 544.0f, ServoPulseUs(0.0f));
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 1472.0f, ServoPulseUs(90.0f));
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 2400.0f, ServoPulseUs(180.0f));
}

static void test_angles_beyond_the_range_are_clamped() {
  TEST_ASSERT_EQUAL_INT(ServoDuty(0.0f), ServoDuty(-20.0f));
  TEST_ASSERT_EQUAL_INT(ServoDuty(180.0f), ServoDuty(1000.0f));
}

static void test_duty_is_a_share_of_20_ms() {
  TEST_ASSERT_EQUAL_INT(1783, ServoDuty(0.0f));  // 544 / 20000 * 65536 = 1782.6
  TEST_ASSERT_EQUAL_INT(4823, ServoDuty(90.0f));
  TEST_ASSERT_EQUAL_INT(7864, ServoDuty(180.0f));
}

static void test_board_follows_to_a_few_hundredths_of_a_degree() {
  constexpr float kUsPerDeg = (kServoMaxUs - kServoMinUs) / 180.0f;
  for (int i = 0; i <= 18000; ++i) {
    const float deg = i * 0.01f;
    const float error_us = PulseOnBoardUs(ServoDuty(deg)) - ServoPulseUs(deg);
    TEST_ASSERT_FLOAT_WITHIN(0.07f, 0.0f, error_us / kUsPerDeg);
  }
}

static void test_tenths_of_a_degree_arrive() {
  for (int i = 0; i < 1800; ++i) {
    TEST_ASSERT_TRUE(PulseOnBoardUs(ServoDuty((i + 1) * 0.1f)) >
                     PulseOnBoardUs(ServoDuty(i * 0.1f)));
  }
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_pulse_range_of_pwmservo);
  RUN_TEST(test_angles_beyond_the_range_are_clamped);
  RUN_TEST(test_duty_is_a_share_of_20_ms);
  RUN_TEST(test_board_follows_to_a_few_hundredths_of_a_degree);
  RUN_TEST(test_tenths_of_a_degree_arrive);
  return UNITY_END();
}
