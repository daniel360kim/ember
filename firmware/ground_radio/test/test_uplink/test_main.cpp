// The way of commands from USB to the radio (pio test -e native).

#include <unity.h>

#include <initializer_list>
#include <vector>

#include "../../src/uplink.h"

using ground::FrameCutter;
using ground::RawFrame;
using ground::Uplink;
using proto::MsgType;

void setUp() {}
void tearDown() {}

namespace {

std::vector<uint8_t> Bytes(MsgType type, std::initializer_list<uint8_t> payload = {}, uint8_t version = 2) {
  std::vector<uint8_t> b{proto::SYNC0, proto::SYNC1, static_cast<uint8_t>(payload.size()), static_cast<uint8_t>(type), version};
  b.insert(b.end(), payload);
  const uint16_t crc = proto::Crc16(b.data() + 2, b.size() - 2);
  b.push_back(crc & 0xFF);
  b.push_back(crc >> 8);
  return b;
}

std::vector<std::vector<uint8_t>> Cut(FrameCutter& cutter, const std::vector<uint8_t>& stream) {
  std::vector<std::vector<uint8_t>> frames;
  for (uint8_t byte : stream)
    if (cutter.Feed(byte))
      frames.emplace_back(cutter.frame().bytes, cutter.frame().bytes + cutter.frame().size);
  return frames;
}

RawFrame Frame(MsgType type) {
  FrameCutter cutter;
  for (uint8_t byte : Bytes(type))
    cutter.Feed(byte);
  return cutter.frame();
}

struct FakeRadio : ground::AckPayloads {
  std::vector<uint8_t> loaded;  // types, in order
  bool empty = true;
  int cleared = 0;
  void Load(const uint8_t* frame, uint8_t) override {
    TEST_ASSERT_TRUE(empty);  // never two at once
    loaded.push_back(frame[3]);
    empty = false;
  }
  bool Empty() override {
    return empty;
  }
  void Clear() override {
    empty = true;
    ++cleared;
  }
};

void test_cuts_frames_of_any_version() {
  FrameCutter cutter;
  auto stream = Bytes(MsgType::kCmdPing, {}, 1);
  const auto second = Bytes(MsgType::kCmdGimbalJog, {1, 2, 3, 4});
  stream.insert(stream.end(), second.begin(), second.end());
  const auto frames = Cut(cutter, stream);
  TEST_ASSERT_EQUAL(2, frames.size());
  TEST_ASSERT_TRUE(frames[0] == Bytes(MsgType::kCmdPing, {}, 1));
  TEST_ASSERT_TRUE(frames[1] == second);
}

void test_finds_the_frame_after_damage() {
  FrameCutter cutter;
  auto damaged = Bytes(MsgType::kCmdGimbalJog, {1, 2, 3, 4});
  damaged[6] ^= 0xFF;
  std::vector<uint8_t> stream{0x00, 0xEB, 0xEB, 0x90, 0xFF};  // noise with a sync and a length that cannot be
  stream.insert(stream.end(), damaged.begin(), damaged.end());
  // cut off after 6 bytes, right before a whole one
  const auto whole = Bytes(MsgType::kCmdDisarm);
  stream.insert(stream.end(), damaged.begin(), damaged.begin() + 6);
  stream.insert(stream.end(), whole.begin(), whole.end());
  stream.insert(stream.end(), whole.begin(), whole.end());
  const auto frames = Cut(cutter, stream);
  TEST_ASSERT_EQUAL(2, frames.size());
  TEST_ASSERT_TRUE(frames[0] == whole);
  TEST_ASSERT_TRUE(frames[1] == whole);
}

void test_longest_frame_fits() {
  FrameCutter cutter;
  const auto longest = Bytes(MsgType::kCmdPing, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25});
  TEST_ASSERT_EQUAL(32, longest.size());
  TEST_ASSERT_EQUAL(1, Cut(cutter, longest).size());
}

void test_one_command_at_a_time_with_a_pause() {
  FakeRadio radio;
  Uplink uplink(radio);
  uplink.Push(Frame(MsgType::kCmdPing), 0);
  uplink.Push(Frame(MsgType::kCmdStatusReq), 0);
  uplink.Poll(0);
  uplink.Poll(40);
  TEST_ASSERT_EQUAL(1, radio.loaded.size());
  radio.empty = true;  // the rocket has it
  uplink.Poll(50);
  uplink.Poll(59);
  TEST_ASSERT_EQUAL(1, radio.loaded.size());
  uplink.Poll(60);
  TEST_ASSERT_EQUAL(2, radio.loaded.size());
  TEST_ASSERT_EQUAL_HEX8(0x24, radio.loaded[1]);
}

void test_a_command_nobody_hears_is_thrown_away() {
  FakeRadio radio;
  Uplink uplink(radio);
  uplink.Push(Frame(MsgType::kCmdArm), 0xFFFFFF00u);  // millis() may wrap meanwhile
  uplink.Push(Frame(MsgType::kCmdDeployTest), 0xFFFFFF00u);
  uplink.Poll(0xFFFFFF00u);
  uplink.Poll(0xFFFFFF00u + 499);
  TEST_ASSERT_EQUAL(0, radio.cleared);
  uplink.Poll(0xFFFFFF00u + 500);
  TEST_ASSERT_EQUAL(1, radio.cleared);
  uplink.Poll(0xFFFFFF00u + 60000);
  TEST_ASSERT_EQUAL(1, radio.loaded.size());
  TEST_ASSERT_TRUE(radio.empty);
}

void test_disarm_overtakes_everything() {
  FakeRadio radio;
  Uplink uplink(radio);
  uplink.Push(Frame(MsgType::kCmdArm), 0);
  uplink.Poll(0);
  for (int i = 0; i < 20; ++i)  // more than fit
    uplink.Push(Frame(MsgType::kCmdGimbalJog), 1);
  uplink.Push(Frame(MsgType::kCmdDisarm), 2);
  TEST_ASSERT_EQUAL(1, radio.cleared);
  uplink.Poll(2);
  TEST_ASSERT_EQUAL_HEX8(0x22, radio.loaded.back());
  radio.empty = true;
  uplink.Poll(20);
  uplink.Poll(40);
  TEST_ASSERT_EQUAL(2, radio.loaded.size());
}

}  // namespace

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_cuts_frames_of_any_version);
  RUN_TEST(test_finds_the_frame_after_damage);
  RUN_TEST(test_longest_frame_fits);
  RUN_TEST(test_one_command_at_a_time_with_a_pause);
  RUN_TEST(test_a_command_nobody_hears_is_thrown_away);
  RUN_TEST(test_disarm_overtakes_everything);
  return UNITY_END();
}
