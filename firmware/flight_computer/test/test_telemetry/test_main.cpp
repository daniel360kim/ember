// Telemetry wire-packing tests (src/comms/telemetry.h).

#include <unity.h>

#include <cmath>

#include "../../src/comms/telemetry.h"
#include "../../src/drivers/imu_mounting.h"

using namespace comms;

void setUp() {}
void tearDown() {}

static void test_quat_w_positive_passthrough() {
  const float q[4] = {0.9f, 0.1f, -0.2f, 0.3f};
  int16_t out[3];
  PackQuat(q, out);
  TEST_ASSERT_EQUAL_INT16((int16_t)(0.1f * 32767.0f), out[0]);
  TEST_ASSERT_EQUAL_INT16((int16_t)(-0.2f * 32767.0f), out[1]);
  TEST_ASSERT_EQUAL_INT16((int16_t)(0.3f * 32767.0f), out[2]);
}

static void test_quat_negated_when_w_negative() {
  // q and -q are the same rotation; wire form must flip signs so that the
  // reconstructed w = sqrt(1-|xyz|^2) >= 0 matches.
  const float q[4] = {-0.9f, 0.1f, -0.2f, 0.3f};
  int16_t out[3];
  PackQuat(q, out);
  TEST_ASSERT_EQUAL_INT16((int16_t)(-0.1f * 32767.0f), out[0]);
  TEST_ASSERT_EQUAL_INT16((int16_t)(0.2f * 32767.0f), out[1]);
  TEST_ASSERT_EQUAL_INT16((int16_t)(-0.3f * 32767.0f), out[2]);
}

static void test_quat_roundtrip_reconstruction() {
  float q[4] = {-0.5f, 0.5f, -0.5f, 0.5f};  // unit
  int16_t out[3];
  PackQuat(q, out);
  const float x = out[0] / 32767.0f, y = out[1] / 32767.0f, z = out[2] / 32767.0f;
  const float w = std::sqrt(std::fmax(0.0f, 1.0f - x * x - y * y - z * z));
  // Receiver-side reconstruction equals the (sign-normalized) original.
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.5f, w);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, -0.5f, x);
}

static void test_gyro_scale() {
  // 2000 dps in rad/s should hit near full scale.
  const float full = 2000.0f / 57.29578f;
  TEST_ASSERT_INT16_WITHIN(60, 32767, PackGyro(full));
  TEST_ASSERT_EQUAL_INT16(0, PackGyro(0.0f));
  // 1 rad/s = 57.29578 dps -> /0.061 ≈ 939 LSB
  TEST_ASSERT_INT16_WITHIN(2, 939, PackGyro(1.0f));
}

static void test_saturation() {
  TEST_ASSERT_EQUAL_INT16(32767, SaturateI16(1e9f));
  TEST_ASSERT_EQUAL_INT16(-32768, SaturateI16(-1e9f));
  TEST_ASSERT_EQUAL_INT16(32767, PackCentiDeg(400.0f));
  TEST_ASSERT_EQUAL_INT16(12345, PackDeciMeters(1234.5f));
  TEST_ASSERT_EQUAL_UINT16(0, PackMilliVolts(-1.0f));
  TEST_ASSERT_EQUAL_UINT16(8100, PackMilliVolts(8.1f));
}

static void test_servo_angles_come_back_as_they_were_sent() {
  for (uint32_t cdeg = 0; cdeg <= 18000; ++cdeg)
    TEST_ASSERT_EQUAL_UINT16(cdeg, PackServoDeg(static_cast<uint16_t>(cdeg) / proto::kCenti));
}

static void test_imu_mounting_remap() {
  // body X = imu X, body Y = -imu Y, body Z = -imu Z (180 deg about X).
  float v[3] = {1.0f, 2.0f, 3.0f};
  drivers::ImuToBody(v);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 1.0f, v[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, -2.0f, v[1]);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, -3.0f, v[2]);
  // On the pad, IMU z reads -1 g (flipped); body z must come out +1 g.
  float f[3] = {0.0f, 0.0f, -9.81f};
  drivers::ImuToBody(f);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 9.81f, f[2]);
  // Raw negation saturates INT16_MIN instead of overflowing.
  int16_t r[3] = {5, -32768, -32768};
  drivers::ImuToBodyRaw(r);
  TEST_ASSERT_EQUAL_INT16(5, r[0]);
  TEST_ASSERT_EQUAL_INT16(32767, r[1]);
  TEST_ASSERT_EQUAL_INT16(32767, r[2]);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_quat_w_positive_passthrough);
  RUN_TEST(test_quat_negated_when_w_negative);
  RUN_TEST(test_quat_roundtrip_reconstruction);
  RUN_TEST(test_gyro_scale);
  RUN_TEST(test_saturation);
  RUN_TEST(test_servo_angles_come_back_as_they_were_sent);
  RUN_TEST(test_imu_mounting_remap);
  return UNITY_END();
}
