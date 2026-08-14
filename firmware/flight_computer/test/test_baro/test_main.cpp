// BMP388 compensation tests. Reference values computed with an independent
// double-precision Python implementation of the datasheet algorithm over a
// realistic trim blob — they lock the NVM parsing (LE/u16/s8 fields, 2^n
// scaling) and the compensation math against regressions.

#include <unity.h>

#include <cstdint>

#include "../../src/drivers/bmp388_compensate.h"

using namespace bmp388;

void setUp() {}
void tearDown() {}

// struct.pack('<HHbhhbbHHbbhbb', 27772, 18782, -10, 1638, -4776, 9, -5,
//             24810, 30875, -13, -10, 16556, 21, -60)
static const uint8_t kTrim[kTrimLen] = {0x7c, 0x6c, 0x5e, 0x49, 0xf6, 0x66, 0x06,
                                        0x58, 0xed, 0x09, 0xfb, 0xea, 0x60, 0x9b,
                                        0x78, 0xf3, 0xf6, 0xac, 0x40, 0x15, 0xc4};

static void test_reference_vectors() {
  const Calib c = ParseCalib(kTrim);

  float t = CompensateTemperature(8388608u, c);
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 22.313862f, t);
  TEST_ASSERT_FLOAT_WITHIN(20.0f, 115755.09f, CompensatePressure(6392000u, t, c));

  t = CompensateTemperature(7500000u, c);
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 6.822942f, t);
  TEST_ASSERT_FLOAT_WITHIN(20.0f, 103796.33f, CompensatePressure(7000000u, t, c));

  t = CompensateTemperature(9000000u, c);
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 32.939551f, t);
  TEST_ASSERT_FLOAT_WITHIN(20.0f, 123998.38f, CompensatePressure(6000000u, t, c));
}

static void test_calib_signed_fields_parse() {
  const Calib c = ParseCalib(kTrim);
  // t3 (-10), p2 (-4776 raw, minus 2^14 offset), p7/p8/p11 negative
  TEST_ASSERT_TRUE(c.par_t3 < 0.0f);
  TEST_ASSERT_TRUE(c.par_p2 < 0.0f);
  TEST_ASSERT_TRUE(c.par_p7 < 0.0f);
  TEST_ASSERT_TRUE(c.par_p8 < 0.0f);
  TEST_ASSERT_TRUE(c.par_p11 < 0.0f);
  TEST_ASSERT_FLOAT_WITHIN(1.0f, 27772.0f * 256.0f, c.par_t1);
}

static void test_altitude() {
  // Standard atmosphere spot checks against the barometric formula.
  TEST_ASSERT_FLOAT_WITHIN(0.5f, 0.0f, PressureToAltitude(101325.0f, 101325.0f));
  // ~110.9 m per kPa near sea level
  const float alt = PressureToAltitude(100125.0f, 101325.0f);
  TEST_ASSERT_FLOAT_WITHIN(3.0f, 100.0f, alt);
  // Monotonic: lower pressure = higher altitude
  TEST_ASSERT_TRUE(PressureToAltitude(95000.0f, 101325.0f) > alt);
  // Negative altitude below reference
  TEST_ASSERT_TRUE(PressureToAltitude(102000.0f, 101325.0f) < 0.0f);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_reference_vectors);
  RUN_TEST(test_calib_signed_fields_parse);
  RUN_TEST(test_altitude);
  return UNITY_END();
}
