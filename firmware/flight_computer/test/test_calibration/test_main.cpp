// Servo calibration and mount tests: which values are allowed, and the EEPROM
// records (src/actuators/calibration.h).

#include <unity.h>

#include <cmath>
#include <cstring>
#include <initializer_list>

#include "../../src/actuators/calibration.h"
#include "../../src/comms/crc16.h"

using namespace actuators;

void setUp() {}
void tearDown() {}

namespace {

// As DefaultCal() in servos.h, which needs Arduino.h, by slot.
constexpr ServoCal kDefaults[kCalSlots] = {{30.0f, 150.0f, 0.0f, 0, 18000},
                                           {90.0f, 6.0f, 1.0f, 3000, 15000},
                                           {90.0f, 6.0f, 1.0f, 3000, 15000},
                                           {90.0f, 1.0f, 1.0f, 0, 18000},
                                           {90.0f, 4.5f, 1.0f, 6700, 11300}};
constexpr ServoCal kSaved[kCalSlots] = {{27.25f, 141.5f, 0.0f, 2050, 14999},
                                        {92.68f, 5.357f, 1.0f, 5500, 13000},
                                        {88.1f, 6.25f, -1.0f, 4412, 13088},
                                        {97.0f, 0.95f, -1.0f, 400, 17600},
                                        {86.5f, 5.2f, 1.0f, 3000, 14000}};
constexpr uint8_t kServoOf[kCalSlots] = {kServoDeploy, kServoJ6, kServoJ7, kServoJ6, kServoJ7};

void CheckSame(const ServoCal& expected, const ServoCal& actual) {
  TEST_ASSERT_EQUAL_FLOAT(expected.a, actual.a);
  TEST_ASSERT_EQUAL_FLOAT(expected.b, actual.b);
  TEST_ASSERT_EQUAL_FLOAT(expected.c, actual.c);
  TEST_ASSERT_EQUAL_UINT16(expected.low_cdeg, actual.low_cdeg);
  TEST_ASSERT_EQUAL_UINT16(expected.high_cdeg, actual.high_cdeg);
}

void CheckSame(const Mount& expected, const Mount& actual) {
  TEST_ASSERT_EQUAL_UINT8(expected.kind, actual.kind);
  TEST_ASSERT_EQUAL_FLOAT(expected.limit_deg, actual.limit_deg);
  TEST_ASSERT_EQUAL_FLOAT(expected.turn_dps, actual.turn_dps);
}

// The record must not count, and the defaults must survive it.
void CheckRefused(uint8_t slot, const uint8_t* record) {
  ServoCal cal = kDefaults[slot];
  TEST_ASSERT_FALSE(DecodeCal(slot, record, &cal));
  CheckSame(kDefaults[slot], cal);
}
void CheckMountRefused(const uint8_t* record) {
  Mount mount = kDefaultMount;
  TEST_ASSERT_FALSE(DecodeMount(record, &mount));
  CheckSame(kDefaultMount, mount);
}

// Makes the CRC right again after a change to the rest of a record.
template <size_t kSize>
void Seal(uint8_t (&record)[kSize]) {
  const uint16_t crc = proto::Crc16(record, kSize - 2);
  record[kSize - 2] = crc & 0xFF;
  record[kSize - 1] = crc >> 8;
}

bool ValidNozzle(
    float center, float ratio, float sign = 1.0f, uint16_t low = 3000, uint16_t high = 15000) {
  const ServoCal cal{center, ratio, sign, low, high};
  const bool j6 = ValidCal(kServoJ6, cal);
  TEST_ASSERT_EQUAL_INT(j6, ValidCal(kServoJ7, cal));
  return j6;
}
bool ValidDeploy(float stowed, float released, uint16_t low = 0, uint16_t high = 18000) {
  return ValidCal(kServoDeploy, {stowed, released, 0.0f, low, high});
}

}  // namespace

// --- Slots ------------------------------------------------------------------

static void test_every_servo_and_mount_has_its_slot() {
  TEST_ASSERT_EQUAL_UINT8(0, CalSlot(kMountXy, kServoDeploy));
  TEST_ASSERT_EQUAL_UINT8(0, CalSlot(kMountPolar, kServoDeploy));  // has nothing to do with it
  TEST_ASSERT_EQUAL_UINT8(1, CalSlot(kMountXy, kServoJ6));
  TEST_ASSERT_EQUAL_UINT8(2, CalSlot(kMountXy, kServoJ7));
  TEST_ASSERT_EQUAL_UINT8(3, CalSlot(kMountPolar, kServoJ6));
  TEST_ASSERT_EQUAL_UINT8(4, CalSlot(kMountPolar, kServoJ7));
}

static void test_defaults_are_valid() {
  for (uint8_t slot = 0; slot < kCalSlots; ++slot)
    TEST_ASSERT_TRUE(ValidCal(kServoOf[slot], kDefaults[slot]));
  TEST_ASSERT_TRUE(ValidMount(kDefaultMount));
  TEST_ASSERT_TRUE(ValidMount(kDefaultPolarMount));
  CheckSame(Mount{0, 5.0f, 400.0f}, kDefaultMount);
  CheckSame(Mount{1, 5.0f, 400.0f}, kDefaultPolarMount);
}

static void test_axis_cal() {
  const AxisCal axis = ToAxisCal(kSaved[2]);
  TEST_ASSERT_EQUAL_FLOAT(88.1f, axis.center_deg);
  TEST_ASSERT_EQUAL_FLOAT(6.25f, axis.deg_per_deg);
  TEST_ASSERT_EQUAL_FLOAT(-1.0f, axis.sign);
}

// --- Records ----------------------------------------------------------------

static void test_records_round_trip() {
  for (uint8_t slot = 0; slot < kCalSlots; ++slot) {
    uint8_t record[kCalRecordSize];
    EncodeCal(slot, kSaved[slot], record);
    ServoCal cal = kDefaults[slot];
    TEST_ASSERT_TRUE(DecodeCal(slot, record, &cal));
    CheckSame(kSaved[slot], cal);
  }
  for (const Mount& saved : {Mount{kMountXy, 4.5f, 30.0f}, Mount{kMountPolar, 7.75f, 612.5f}}) {
    uint8_t record[kMountRecordSize];
    EncodeMount(saved, record);
    Mount mount = kDefaultMount;
    TEST_ASSERT_TRUE(DecodeMount(record, &mount));
    CheckSame(saved, mount);
  }
}

// The layout itself: a firmware that reads it differently must bump kCalLayout
// or kMountLayout, or it takes an old record for something else.
static void test_record_layouts() {
  uint8_t record[kCalRecordSize];
  EncodeCal(3, {92.5f, 5.25f, -1.0f, 0x1234, 0x4321}, record);
  const uint8_t expected[] = {'C',  'L',  2,    3,    0x00, 0x00, 0xB9, 0x42, 0x00, 0x00,
                              0xA8, 0x40, 0x00, 0x00, 0x80, 0xBF, 0x34, 0x12, 0x21, 0x43};
  static_assert(sizeof(expected) + 2 == kCalRecordSize);
  TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, record, sizeof(expected));
  TEST_ASSERT_EQUAL_HEX8(proto::Crc16(expected, sizeof(expected)) & 0xFF, record[20]);
  TEST_ASSERT_EQUAL_HEX8(proto::Crc16(expected, sizeof(expected)) >> 8, record[21]);

  uint8_t mount[kMountRecordSize];
  EncodeMount({kMountPolar, 8.0f, 400.0f}, mount);
  const uint8_t wanted[] = {'M', 'T', 1, 1, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0xC8, 0x43};
  static_assert(sizeof(wanted) + 2 == kMountRecordSize);
  TEST_ASSERT_EQUAL_HEX8_ARRAY(wanted, mount, sizeof(wanted));
  TEST_ASSERT_EQUAL_HEX8(proto::Crc16(wanted, sizeof(wanted)) & 0xFF, mount[12]);
  TEST_ASSERT_EQUAL_HEX8(proto::Crc16(wanted, sizeof(wanted)) >> 8, mount[13]);
}

static void test_empty_eeprom_leaves_defaults() {
  for (const int fill : {0xFF, 0x00}) {
    uint8_t record[kCalRecordSize];
    std::memset(record, fill, sizeof(record));
    for (uint8_t slot = 0; slot < kCalSlots; ++slot)
      CheckRefused(slot, record);
    CheckMountRefused(record);
  }
}

static void test_any_flipped_bit_leaves_defaults() {
  for (uint8_t slot = 0; slot < kCalSlots; ++slot) {
    for (size_t bit = 0; bit < 8 * kCalRecordSize; ++bit) {
      uint8_t record[kCalRecordSize];
      EncodeCal(slot, kSaved[slot], record);
      record[bit / 8] ^= 1 << (bit % 8);
      CheckRefused(slot, record);
    }
  }
  for (size_t bit = 0; bit < 8 * kMountRecordSize; ++bit) {
    uint8_t record[kMountRecordSize];
    EncodeMount(kDefaultPolarMount, record);
    record[bit / 8] ^= 1 << (bit % 8);
    CheckMountRefused(record);
  }
}

// A power cut while a record is written leaves the start of the new one and the
// end of the old one.
template <size_t kSize, typename Check>
static void CheckHalfWritten(const uint8_t (&before)[kSize],
                             const uint8_t (&after)[kSize],
                             Check check) {
  int mixtures = 0;
  for (size_t written = 1; written < kSize; ++written) {
    uint8_t record[kSize];
    std::memcpy(record, before, kSize);
    std::memcpy(record, after, written);
    if (std::memcmp(record, before, kSize) != 0 && std::memcmp(record, after, kSize) != 0) {
      check(record);
      ++mixtures;
    }
  }
  TEST_ASSERT_GREATER_THAN_INT(3, mixtures);
}

static void test_half_written_record_leaves_defaults() {
  for (uint8_t slot = 0; slot < kCalSlots; ++slot) {
    uint8_t before[kCalRecordSize], after[kCalRecordSize];
    EncodeCal(slot, kDefaults[slot], before);
    EncodeCal(slot, kSaved[slot], after);
    CheckHalfWritten(before, after, [&](const uint8_t* record) { CheckRefused(slot, record); });
  }
  uint8_t before[kMountRecordSize], after[kMountRecordSize];
  EncodeMount({kMountXy, 4.5f, 401.0f}, before);
  EncodeMount(kDefaultPolarMount, after);
  CheckHalfWritten(before, after, CheckMountRefused);
}

// With a CRC that fits, so that each of these checks has to stand by itself.
static void test_wrong_header_leaves_defaults() {
  uint8_t good[kCalRecordSize], record[kCalRecordSize];
  EncodeCal(1, kSaved[1], good);
  for (const size_t byte : {0, 1, 2}) {  // magic, layout
    std::memcpy(record, good, sizeof(record));
    record[byte] ^= 0x03;
    Seal(record);
    CheckRefused(1, record);
  }
  // The record of another servo, or of the same servo on the other mount, valid as
  // it is, does not count for this one.
  for (uint8_t slot = 0; slot < kCalSlots; ++slot) {
    if (slot != 1)
      CheckRefused(slot, good);
  }
  // Nor is there a slot beyond the last.
  EncodeCal(kCalSlots, kSaved[1], record);
  ServoCal cal = kDefaults[1];
  TEST_ASSERT_FALSE(DecodeCal(kCalSlots, record, &cal));

  uint8_t mount[kMountRecordSize];
  for (const size_t byte : {0, 1, 2}) {
    EncodeMount(kDefaultPolarMount, mount);
    mount[byte] ^= 0x03;
    Seal(mount);
    CheckMountRefused(mount);
  }
}

static void test_invalid_values_leave_defaults() {
  const ServoCal bad[kCalSlots] = {{30.0f, 35.0f, 0.0f, 0, 18000},
                                   {10.0f, 6.0f, 1.0f, 3000, 15000},
                                   {90.0f, NAN, 1.0f, 3000, 15000},
                                   {90.0f, 1.0f, 1.0f, 0, 18001},
                                   {90.0f, 6.0f, 0.0f, 3000, 15000}};
  for (uint8_t slot = 0; slot < kCalSlots; ++slot) {
    uint8_t record[kCalRecordSize];
    EncodeCal(slot, bad[slot], record);
    CheckRefused(slot, record);
  }
  for (const Mount& mount :
       {Mount{2, 5.0f, 400.0f}, Mount{kMountPolar, 15.5f, 400.0f}, Mount{kMountPolar, 8.0f, NAN}}) {
    uint8_t record[kMountRecordSize];
    EncodeMount(mount, record);
    CheckMountRefused(record);
  }
}

// --- What is allowed ------------------------------------------------------------

static void test_nozzle_servo_limits() {
  // The centre has to be within the limits.
  TEST_ASSERT_TRUE(ValidNozzle(30.0f, 6.0f));
  TEST_ASSERT_TRUE(ValidNozzle(150.0f, 6.0f));
  TEST_ASSERT_FALSE(ValidNozzle(29.99f, 6.0f));
  TEST_ASSERT_FALSE(ValidNozzle(150.01f, 6.0f));
  TEST_ASSERT_TRUE(ValidNozzle(0.0f, 6.0f, 1.0f, 0, 1000));
  TEST_ASSERT_TRUE(ValidNozzle(180.0f, 6.0f, 1.0f, 17000, 18000));
  // Ratio 0.2..12. The full deflection need not fit.
  TEST_ASSERT_TRUE(ValidNozzle(90.0f, 0.2f));
  TEST_ASSERT_TRUE(ValidNozzle(90.0f, 12.0f, 1.0f, 8900, 9900));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 0.19f));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 12.01f));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, -6.0f));  // the sign has a number of its own
  // Sign
  TEST_ASSERT_TRUE(ValidNozzle(90.0f, 6.0f, -1.0f));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, 0.0f));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, 0.5f));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, -2.0f));
}

static void test_deploy_limits() {
  TEST_ASSERT_TRUE(ValidDeploy(0.0f, 180.0f));
  TEST_ASSERT_TRUE(ValidDeploy(180.0f, 0.0f));  // may turn either way
  TEST_ASSERT_FALSE(ValidDeploy(-0.01f, 90.0f));
  TEST_ASSERT_FALSE(ValidDeploy(90.0f, 180.01f));
  TEST_ASSERT_TRUE(ValidDeploy(60.0f, 70.0f));
  TEST_ASSERT_TRUE(ValidDeploy(70.0f, 60.0f));
  TEST_ASSERT_FALSE(ValidDeploy(60.0f, 69.99f));
  TEST_ASSERT_FALSE(ValidDeploy(69.99f, 60.0f));
  // Both angles have to be reached, or the chute stays in or falls out.
  TEST_ASSERT_TRUE(ValidDeploy(30.1f, 150.07f, 3010, 15007));  // hundredths are exact
  TEST_ASSERT_TRUE(ValidDeploy(150.07f, 30.1f, 3010, 15007));
  TEST_ASSERT_FALSE(ValidDeploy(30.1f, 150.07f, 3011, 15007));
  TEST_ASSERT_FALSE(ValidDeploy(30.1f, 150.07f, 3010, 15006));
  TEST_ASSERT_FALSE(ValidDeploy(150.07f, 30.1f, 3011, 15007));
  TEST_ASSERT_FALSE(ValidDeploy(150.07f, 30.1f, 3010, 15006));
}

static void test_the_limits_themselves() {
  TEST_ASSERT_TRUE(ValidNozzle(90.0f, 6.0f, 1.0f, 0, 18000));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, 1.0f, 0, 18001));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, 1.0f, 0, 65535));
  TEST_ASSERT_TRUE(ValidNozzle(90.0f, 6.0f, 1.0f, 8500, 9500));  // at least 10° apart
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, 1.0f, 8500, 9499));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, 1.0f, 15000, 3000));  // the wrong way round
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, 1.0f, 65535, 0));
  TEST_ASSERT_FALSE(ValidNozzle(90.0f, 6.0f, 1.0f, 65000, 100));  // nothing wraps around
}

static void test_mount_limits() {
  for (const uint8_t kind : {kMountXy, kMountPolar}) {
    TEST_ASSERT_TRUE(ValidMount({kind, 1.0f, 30.0f}));
    TEST_ASSERT_TRUE(ValidMount({kind, 15.0f, 2000.0f}));
    TEST_ASSERT_FALSE(ValidMount({kind, 0.99f, 400.0f}));
    TEST_ASSERT_FALSE(ValidMount({kind, 15.01f, 400.0f}));
    TEST_ASSERT_FALSE(ValidMount({kind, 5.0f, 29.9f}));
    TEST_ASSERT_FALSE(ValidMount({kind, 5.0f, 2000.5f}));
    for (const float bad : {NAN, INFINITY, -INFINITY}) {
      TEST_ASSERT_FALSE(ValidMount({kind, bad, 400.0f}));
      TEST_ASSERT_FALSE(ValidMount({kind, 5.0f, bad}));
    }
  }
  TEST_ASSERT_FALSE(ValidMount({2, 5.0f, 400.0f}));
  TEST_ASSERT_FALSE(ValidMount({255, 5.0f, 400.0f}));
}

static void test_not_a_number_is_never_valid() {
  for (const float bad : {NAN, INFINITY, -INFINITY}) {
    for (uint8_t slot = 0; slot < kCalSlots; ++slot) {
      const ServoCal good = kSaved[slot];
      const uint8_t servo = kServoOf[slot];
      TEST_ASSERT_TRUE(ValidCal(servo, good));
      TEST_ASSERT_FALSE(ValidCal(servo, {bad, good.b, good.c, good.low_cdeg, good.high_cdeg}));
      TEST_ASSERT_FALSE(ValidCal(servo, {good.a, bad, good.c, good.low_cdeg, good.high_cdeg}));
      TEST_ASSERT_FALSE(ValidCal(servo, {good.a, good.b, bad, good.low_cdeg, good.high_cdeg}));
    }
  }
}

static void test_unknown_servo_is_never_valid() {
  TEST_ASSERT_FALSE(ValidCal(kServoCount, kSaved[1]));
  TEST_ASSERT_FALSE(ValidCal(255, kSaved[0]));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_every_servo_and_mount_has_its_slot);
  RUN_TEST(test_defaults_are_valid);
  RUN_TEST(test_axis_cal);
  RUN_TEST(test_records_round_trip);
  RUN_TEST(test_record_layouts);
  RUN_TEST(test_empty_eeprom_leaves_defaults);
  RUN_TEST(test_any_flipped_bit_leaves_defaults);
  RUN_TEST(test_half_written_record_leaves_defaults);
  RUN_TEST(test_wrong_header_leaves_defaults);
  RUN_TEST(test_invalid_values_leave_defaults);
  RUN_TEST(test_nozzle_servo_limits);
  RUN_TEST(test_deploy_limits);
  RUN_TEST(test_the_limits_themselves);
  RUN_TEST(test_mount_limits);
  RUN_TEST(test_not_a_number_is_never_valid);
  RUN_TEST(test_unknown_servo_is_never_valid);
  return UNITY_END();
}
