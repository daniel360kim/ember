// Protocol frame codec tests. The hex golden vectors here are duplicated in
// ground_station/shared/test_vectors.json — the Python side round-trips the
// same bytes. Change them together.

#include <unity.h>

#include <cstring>
#include <string>
#include <vector>

#include "../../src/comms/crc16.h"
#include "../../src/comms/frame.h"
#include "protocol.h"

using namespace proto;

void setUp() {}
void tearDown() {}

static std::vector<uint8_t> FromHex(const std::string& hex) {
  std::vector<uint8_t> out;
  for (size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<uint8_t>(std::stoi(hex.substr(i, 2), nullptr, 16)));
  }
  return out;
}

// --- CRC16 --------------------------------------------------------------

static void test_crc16_check_value() {
  const uint8_t msg[] = "123456789";
  TEST_ASSERT_EQUAL_HEX16(0x29B1, Crc16(msg, 9));
}

static void test_crc16_incremental_matches_oneshot() {
  const uint8_t msg[] = {0x18, 0x10, 0x01, 0xAA, 0x55};
  uint16_t inc = Crc16(msg, 2);
  inc = Crc16(msg + 2, 3, inc);
  TEST_ASSERT_EQUAL_HEX16(Crc16(msg, 5), inc);
}

// --- Golden vectors (shared with the ground station) ---------------------

static void CheckGolden(MsgType type, const void* payload, uint8_t len, const char* hex) {
  uint8_t buf[MAX_FRAME];
  const size_t n = EncodeFrame(type, payload, len, buf);
  const auto expect = FromHex(hex);
  TEST_ASSERT_EQUAL_UINT32(expect.size(), n);
  TEST_ASSERT_EQUAL_HEX8_ARRAY(expect.data(), buf, n);

  FrameParser p;
  bool done = false;
  for (size_t i = 0; i < n; ++i)
    done = p.Feed(buf[i]);
  TEST_ASSERT_TRUE(done);
  TEST_ASSERT_EQUAL_HEX8(static_cast<uint8_t>(type), static_cast<uint8_t>(p.type()));
  TEST_ASSERT_EQUAL_UINT8(len, p.len());
  if (len)
    TEST_ASSERT_EQUAL_HEX8_ARRAY(payload, p.payload(), len);
}

static void test_golden_ping() {
  CheckGolden(MsgType::kCmdPing, nullptr, 0, "eb9000200238ea");
}

static void test_golden_arm() {
  CmdArm arm{ARM_MAGIC};
  CheckGolden(MsgType::kCmdArm, &arm, sizeof(arm), "eb90042102214d52411d2a");
}

static void test_golden_ack() {
  Ack ack{static_cast<uint8_t>(MsgType::kCmdPing), static_cast<uint8_t>(AckStatus::kOk)};
  CheckGolden(MsgType::kAck, &ack, sizeof(ack), "eb9002400220009553");
}

static void test_golden_telem_fast() {
  TelemFast t{};
  t.t_ms = 123456;
  t.q_xyz[0] = 1000;
  t.q_xyz[1] = -2000;
  t.q_xyz[2] = 3000;
  t.gyro[0] = 100;
  t.gyro[1] = -200;
  t.gyro[2] = 300;
  t.gimbal_x = -150;
  t.gimbal_y = 275;
  t.alt_dm = 1234;
  t.state = static_cast<uint8_t>(FlightState::kBoost);
  t.flags = kFlagArmed | kFlagSdOk;
  CheckGolden(MsgType::kTelemFast,
              &t,
              sizeof(t),
              "eb9018100240e20100e80330f8b80b640038ff2c016aff1301d2040205104c");
}

static void test_golden_telem_imu() {
  TelemImu t{};
  t.t_ms = 55555;
  t.accel[0] = 120;
  t.accel[1] = -80;
  t.accel[2] = 20100;
  CheckGolden(MsgType::kTelemImu, &t, sizeof(t), "eb900a120203d900007800b0ff844e25f0");
}

static void test_golden_pid_set() {
  CmdPidSet c{0, 4.0f, 0.5f, 1.25f};
  CheckGolden(MsgType::kCmdPidSet, &c, sizeof(c), "eb900d250200000080400000003f0000a03fd905");
}

// New in version 2.

static void test_golden_cal_get() {
  CmdCalGet c{2};
  CheckGolden(MsgType::kCmdCalGet, &c, sizeof(c), "eb90012f0202a31e");
}

static void test_golden_cal_set() {
  CmdCalSet c{1, 92.5f, 5.25f, -1.0f, 3050, 14975};
  CheckGolden(
      MsgType::kCmdCalSet, &c, sizeof(c), "eb90113002010000b9420000a840000080bfea0b7f3ac690");
}

static void test_golden_servo_raw() {
  CmdServoRaw c{0, 17950};
  CheckGolden(MsgType::kCmdServoRaw, &c, sizeof(c), "eb90033102001e465983");
}

static void test_golden_cal_data() {
  CalData c{0, kStored, 30.0f, 150.0f, 0.0f, 0, 18000};
  CheckGolden(
      MsgType::kCalData, &c, sizeof(c), "eb90124a0200010000f041000016430000000000005046d55e");
}

static void test_golden_ack_storage_failed() {
  Ack ack{static_cast<uint8_t>(MsgType::kCmdCalSet),
          static_cast<uint8_t>(AckStatus::kStorageFailed)};
  CheckGolden(MsgType::kAck, &ack, sizeof(ack), "eb9002400230070120");
  ack.cmd = static_cast<uint8_t>(MsgType::kCmdMountSet);
  CheckGolden(MsgType::kAck, &ack, sizeof(ack), "eb9002400233075275");
}

static void test_golden_telem_servo() {
  TelemServo t{123456, {3000, 17995, 1}, 5};
  CheckGolden(MsgType::kTelemServo, &t, sizeof(t), "eb900b130240e20100b80b4b460100057abf");
}

static void test_golden_mount_get() {
  CheckGolden(MsgType::kCmdMountGet, nullptr, 0, "eb90003202298f");
}

static void test_golden_mount_set() {
  CmdMountSet c{1, 8.0f, 400.0f};
  CheckGolden(MsgType::kCmdMountSet, &c, sizeof(c), "eb9009330201000000410000c8435372");
}

static void test_golden_mount_data() {
  MountData d{1, kStored, 7.5f, 612.5f};
  CheckGolden(MsgType::kMountData, &d, sizeof(d), "eb900a4b0201010000f040002019448bf9");
}

// --- Parser robustness ---------------------------------------------------

static std::vector<uint8_t> Encode(MsgType type, const void* payload, uint8_t len) {
  std::vector<uint8_t> buf(MAX_FRAME);
  buf.resize(EncodeFrame(type, payload, len, buf.data()));
  return buf;
}

static void test_parser_resyncs_after_garbage() {
  const auto good = Encode(MsgType::kCmdPing, nullptr, 0);
  std::vector<uint8_t> stream = {0x00, 0xFF, 0xEB, 0x42, 0xEB, 0xEB, 0x90};
  // 0xEB 0x42 = false sync start; 0xEB 0xEB 0x90 = sync pair preceded by a
  // stray sync byte. That last 0xEB 0x90 opens a frame whose "len" will be
  // good[0] = 0xEB -> length error, then the real frame must still parse.
  stream.insert(stream.end(), good.begin(), good.end());
  stream.insert(stream.end(), good.begin(), good.end());

  FrameParser p;
  int frames = 0;
  for (uint8_t b : stream)
    frames += p.Feed(b) ? 1 : 0;
  TEST_ASSERT_EQUAL_INT(1, frames);  // first copy consumed by the false header
  TEST_ASSERT_EQUAL_UINT32(1, p.length_errors());
}

static void test_parser_rejects_corrupt_byte_everywhere() {
  CmdGimbalJog jog{-500, 500};
  const auto good = Encode(MsgType::kCmdGimbalJog, &jog, sizeof(jog));
  // Flip one bit at each position after the sync pair; none may yield a frame.
  for (size_t i = 2; i < good.size(); ++i) {
    auto bad = good;
    bad[i] ^= 0x01;
    FrameParser p;
    int frames = 0;
    for (uint8_t b : bad)
      frames += p.Feed(b) ? 1 : 0;
    TEST_ASSERT_EQUAL_INT_MESSAGE(0, frames, "corrupted frame accepted");
    // The parser must recover; a corrupted length field may consume bytes of
    // the next frame (no backtracking), so feed two good frames and require
    // that at least the second one parses.
    for (uint8_t b : good)
      frames += p.Feed(b) ? 1 : 0;
    for (uint8_t b : good)
      frames += p.Feed(b) ? 1 : 0;
    TEST_ASSERT_GREATER_OR_EQUAL_INT_MESSAGE(1, frames, "parser did not recover");
  }
}

static void test_parser_version_mismatch_counted() {
  // Older and newer alike: the firmware speaks one version only.
  for (const int version : {PROTOCOL_VERSION - 1, PROTOCOL_VERSION + 1}) {
    auto f = Encode(MsgType::kCmdPing, nullptr, 0);
    f[4] = static_cast<uint8_t>(version);
    const uint16_t crc = Crc16(&f[2], 3);
    f[5] = crc & 0xFF;
    f[6] = crc >> 8;
    FrameParser p;
    int frames = 0;
    for (uint8_t b : f)
      frames += p.Feed(b) ? 1 : 0;
    TEST_ASSERT_EQUAL_INT(0, frames);
    TEST_ASSERT_EQUAL_UINT32(1, p.version_errors());
    TEST_ASSERT_EQUAL_UINT32(0, p.crc_errors());
  }
}

static void test_parser_back_to_back_and_split() {
  TelemStatus s{};
  s.t_ms = 42;
  s.vbatt_mV = 8100;
  const auto a = Encode(MsgType::kTelemStatus, &s, sizeof(s));
  const auto b = Encode(MsgType::kCmdPing, nullptr, 0);
  std::vector<uint8_t> stream;
  stream.insert(stream.end(), a.begin(), a.end());
  stream.insert(stream.end(), b.begin(), b.end());

  FrameParser p;
  int frames = 0;
  for (uint8_t byte : stream) {
    if (p.Feed(byte)) {
      ++frames;
      if (frames == 1) {
        TelemStatus out{};
        TEST_ASSERT_TRUE(p.Get(&out));
        TEST_ASSERT_EQUAL_UINT32(42, out.t_ms);
        TEST_ASSERT_EQUAL_UINT16(8100, out.vbatt_mV);
      }
    }
  }
  TEST_ASSERT_EQUAL_INT(2, frames);
}

static void test_get_rejects_wrong_length() {
  const auto f = Encode(MsgType::kCmdPing, nullptr, 0);
  FrameParser p;
  bool done = false;
  for (uint8_t b : f)
    done = p.Feed(b) || done;
  TEST_ASSERT_TRUE(done);
  Ack ack{};
  TEST_ASSERT_FALSE(p.Get(&ack));
}

static void test_encode_rejects_oversize() {
  uint8_t big[MAX_PAYLOAD + 1] = {};
  uint8_t out[64];
  TEST_ASSERT_EQUAL_UINT32(0, EncodeFrame(MsgType::kTelemFast, big, sizeof(big), out));
}

static void test_frames_fit_nrf24() {
  TEST_ASSERT_LESS_OR_EQUAL_UINT32(32, MAX_FRAME);
  TEST_ASSERT_LESS_OR_EQUAL_UINT32(MAX_PAYLOAD, sizeof(TelemFast));
  TEST_ASSERT_LESS_OR_EQUAL_UINT32(MAX_PAYLOAD, sizeof(TelemStatus));
  TEST_ASSERT_LESS_OR_EQUAL_UINT32(MAX_PAYLOAD, sizeof(LogChunk));
  TEST_ASSERT_LESS_OR_EQUAL_UINT32(MAX_PAYLOAD, sizeof(TestResult));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_crc16_check_value);
  RUN_TEST(test_crc16_incremental_matches_oneshot);
  RUN_TEST(test_golden_ping);
  RUN_TEST(test_golden_arm);
  RUN_TEST(test_golden_ack);
  RUN_TEST(test_golden_telem_fast);
  RUN_TEST(test_golden_telem_imu);
  RUN_TEST(test_golden_pid_set);
  RUN_TEST(test_golden_cal_get);
  RUN_TEST(test_golden_cal_set);
  RUN_TEST(test_golden_servo_raw);
  RUN_TEST(test_golden_cal_data);
  RUN_TEST(test_golden_ack_storage_failed);
  RUN_TEST(test_golden_telem_servo);
  RUN_TEST(test_golden_mount_get);
  RUN_TEST(test_golden_mount_set);
  RUN_TEST(test_golden_mount_data);
  RUN_TEST(test_parser_resyncs_after_garbage);
  RUN_TEST(test_parser_rejects_corrupt_byte_everywhere);
  RUN_TEST(test_parser_version_mismatch_counted);
  RUN_TEST(test_parser_back_to_back_and_split);
  RUN_TEST(test_get_rejects_wrong_length);
  RUN_TEST(test_encode_rejects_oversize);
  RUN_TEST(test_frames_fit_nrf24);
  return UNITY_END();
}
