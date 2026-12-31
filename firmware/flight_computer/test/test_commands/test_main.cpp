// Command dispatcher tests with mock transport + actions.

#include <unity.h>

#include <cstring>
#include <vector>

#include "../../src/comms/commands.h"
#include "../../src/comms/frame.h"
#include "../../src/comms/transport.h"

using namespace comms;
using namespace proto;

void setUp() {}
void tearDown() {}

namespace {

class MockTransport : public Transport {
public:
  explicit MockTransport(bool usb) : usb_(usb) {}

  void SendFrame(const uint8_t* frame, size_t len) override {
    sent_.emplace_back(frame, frame + len);
  }
  bool Poll() override {
    return false;
  }
  const FrameParser& parser() const override {
    return parser_;
  }
  bool IsUsb() const override {
    return usb_;
  }

  // Encode + feed a frame so parser() holds it.
  void Inject(MsgType type, const void* payload, uint8_t len) {
    uint8_t buf[MAX_FRAME];
    const size_t n = EncodeFrame(type, payload, len, buf);
    bool done = false;
    for (size_t i = 0; i < n; ++i)
      done = parser_.Feed(buf[i]);
    TEST_ASSERT_TRUE(done);
  }

  // Decodes frame #i of the sent list.
  MsgType SentType(size_t i) const {
    return static_cast<MsgType>(sent_[i][3]);
  }
  Ack SentAck(size_t i) const {
    Ack a{};
    std::memcpy(&a, &sent_[i][5], sizeof(a));
    return a;
  }

  std::vector<std::vector<uint8_t>> sent_;

private:
  FrameParser parser_;
  bool usb_;
};

class MockActions : public CommandActions {
public:
  AckStatus Arm() override {
    ++arm_calls;
    return arm_result;
  }
  AckStatus Disarm() override {
    ++disarm_calls;
    return AckStatus::kOk;
  }
  AckStatus DeployTest() override {
    ++deploy_calls;
    return deploy_result;
  }
  AckStatus ServoTest(uint8_t s, int16_t a) override {
    last_servo = s;
    last_angle = a;
    return AckStatus::kOk;
  }
  AckStatus GimbalJog(int16_t x, int16_t y) override {
    last_jog_x = x;
    last_jog_y = y;
    return AckStatus::kOk;
  }
  AckStatus AltZero() override {
    return AckStatus::kOk;
  }
  AckStatus SetTelemRate(uint8_t hz) override {
    return (hz >= 1 && hz <= 50) ? AckStatus::kOk : AckStatus::kBadParam;
  }
  AckStatus SetPid(const CmdPidSet& g) override {
    gains[g.axis] = g;
    return AckStatus::kOk;
  }
  AckStatus GetPid(uint8_t axis, PidGains* out) override {
    if (axis > 1)
      return AckStatus::kBadParam;
    out->axis = axis;
    out->kp = gains[axis].kp;
    out->ki = gains[axis].ki;
    out->kd = gains[axis].kd;
    return AckStatus::kOk;
  }
  AckStatus RequestStatus() override {
    return AckStatus::kOk;
  }
  AckStatus StartLogList() override {
    ++log_list_calls;
    return AckStatus::kOk;
  }
  AckStatus StartLogRead(uint16_t) override {
    return AckStatus::kOk;
  }
  AckStatus RunTest(uint8_t) override {
    return AckStatus::kOk;
  }
  AckStatus ListTests() override {
    return AckStatus::kOk;
  }
  AckStatus GetCal(uint8_t servo, CalData* out) override {
    if (servo > 2)
      return AckStatus::kBadParam;
    *out = cal;
    return AckStatus::kOk;
  }
  AckStatus SetCal(const CmdCalSet& c) override {
    ++cal_set_calls;
    last_cal = c;
    return cal_set_result;
  }
  AckStatus ServoRaw(uint8_t s, uint16_t a) override {
    ++raw_calls;
    last_servo = s;
    last_raw_angle = a;
    return raw_result;
  }
  AckStatus GetMount(MountData* out) override {
    *out = mount;
    return AckStatus::kOk;
  }
  AckStatus SetMount(const CmdMountSet& m) override {
    ++mount_set_calls;
    last_mount = m;
    return mount_set_result;
  }

  int arm_calls = 0, disarm_calls = 0, deploy_calls = 0, log_list_calls = 0;
  int cal_set_calls = 0, raw_calls = 0, mount_set_calls = 0;
  AckStatus arm_result = AckStatus::kOk;
  AckStatus deploy_result = AckStatus::kOk;
  uint8_t last_servo = 255;
  int16_t last_angle = 0, last_jog_x = 0, last_jog_y = 0;
  CmdPidSet gains[2] = {};
  CalData cal{};
  CmdCalSet last_cal{};
  AckStatus cal_set_result = AckStatus::kOk;
  AckStatus raw_result = AckStatus::kOk;
  uint16_t last_raw_angle = 0;
  MountData mount{};
  CmdMountSet last_mount{};
  AckStatus mount_set_result = AckStatus::kOk;
};

}  // namespace

static void test_ping_acked() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  t.Inject(MsgType::kCmdPing, nullptr, 0);
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT32(1, t.sent_.size());
  TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kAck, (uint8_t)t.SentType(0));
  TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kCmdPing, t.SentAck(0).cmd);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kOk, t.SentAck(0).status);
}

static void test_arm_requires_magic() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  CmdArm bad{0xDEADBEEF};
  t.Inject(MsgType::kCmdArm, &bad, sizeof(bad));
  d.Handle(t);
  TEST_ASSERT_EQUAL_INT(0, a.arm_calls);  // action never reached
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kBadMagic, t.SentAck(0).status);

  CmdArm good{ARM_MAGIC};
  t.Inject(MsgType::kCmdArm, &good, sizeof(good));
  d.Handle(t);
  TEST_ASSERT_EQUAL_INT(1, a.arm_calls);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kOk, t.SentAck(1).status);
}

static void test_arm_wrong_state_propagates() {
  MockActions a;
  a.arm_result = AckStatus::kWrongState;
  CommandDispatcher d(a);
  MockTransport t(false);
  CmdArm good{ARM_MAGIC};
  t.Inject(MsgType::kCmdArm, &good, sizeof(good));
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kWrongState, t.SentAck(0).status);
}

static void test_deploy_test_requires_magic() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  CmdDeployTest bad{ARM_MAGIC};  // wrong magic for deploy
  t.Inject(MsgType::kCmdDeployTest, &bad, sizeof(bad));
  d.Handle(t);
  TEST_ASSERT_EQUAL_INT(0, a.deploy_calls);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kBadMagic, t.SentAck(0).status);
}

static void test_log_commands_refused_on_radio() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport radio(false);
  radio.Inject(MsgType::kCmdLogList, nullptr, 0);
  d.Handle(radio);
  TEST_ASSERT_EQUAL_INT(0, a.log_list_calls);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kNotSupported, radio.SentAck(0).status);

  MockTransport usb(true);
  usb.Inject(MsgType::kCmdLogList, nullptr, 0);
  d.Handle(usb);
  TEST_ASSERT_EQUAL_INT(1, a.log_list_calls);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kOk, usb.SentAck(0).status);
}

static void test_pid_get_sends_gains_then_ack() {
  MockActions a;
  a.gains[1] = CmdPidSet{1, 2.0f, 0.25f, 0.5f};
  CommandDispatcher d(a);
  MockTransport t(true);
  CmdPidGet get{1};
  t.Inject(MsgType::kCmdPidGet, &get, sizeof(get));
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT32(2, t.sent_.size());
  TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kPidGains, (uint8_t)t.SentType(0));
  PidGains g{};
  std::memcpy(&g, &t.sent_[0][5], sizeof(g));
  TEST_ASSERT_EQUAL_UINT8(1, g.axis);
  TEST_ASSERT_EQUAL_FLOAT(2.0f, g.kp);
  TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kAck, (uint8_t)t.SentType(1));
}

static void test_servo_and_jog_params() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  CmdServoTest st{2, -450};
  t.Inject(MsgType::kCmdServoTest, &st, sizeof(st));
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT8(2, a.last_servo);
  TEST_ASSERT_EQUAL_INT16(-450, a.last_angle);

  CmdGimbalJog jog{-300, 480};
  t.Inject(MsgType::kCmdGimbalJog, &jog, sizeof(jog));
  d.Handle(t);
  TEST_ASSERT_EQUAL_INT16(-300, a.last_jog_x);
  TEST_ASSERT_EQUAL_INT16(480, a.last_jog_y);
}

static void test_cal_get_sends_data_then_ack() {
  MockActions a;
  a.cal = CalData{1, kStored, 92.5f, 5.25f, -1.0f, 3000, 14950};
  CommandDispatcher d(a);
  MockTransport t(false);  // the radio may ask, too
  CmdCalGet get{1};
  t.Inject(MsgType::kCmdCalGet, &get, sizeof(get));
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT32(2, t.sent_.size());
  TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kCalData, (uint8_t)t.SentType(0));
  TEST_ASSERT_EQUAL_UINT32(sizeof(CalData) + FRAME_OVERHEAD, t.sent_[0].size());
  TEST_ASSERT_EQUAL_HEX8_ARRAY((const uint8_t*)&a.cal, &t.sent_[0][5], sizeof(CalData));
  TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kAck, (uint8_t)t.SentType(1));
  TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kCmdCalGet, t.SentAck(1).cmd);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kOk, t.SentAck(1).status);
}

static void test_cal_get_refused_sends_only_ack() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  CmdCalGet get{3};
  t.Inject(MsgType::kCmdCalGet, &get, sizeof(get));
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT32(1, t.sent_.size());
  TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kAck, (uint8_t)t.SentType(0));
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kBadParam, t.SentAck(0).status);
}

static void test_cal_set_passes_everything_on() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  CmdCalSet set{2, 88.75f, 6.5f, 1.0f, 2525, 15075};
  t.Inject(MsgType::kCmdCalSet, &set, sizeof(set));
  d.Handle(t);
  TEST_ASSERT_EQUAL_INT(1, a.cal_set_calls);
  TEST_ASSERT_EQUAL_HEX8_ARRAY((const uint8_t*)&set, (const uint8_t*)&a.last_cal, sizeof(set));
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kOk, t.SentAck(0).status);

  // What is allowed is for the application to say: the dispatcher hands bad
  // values over unchanged, and every answer back.
  const CmdCalSet bad{7, -1.0f, 1e9f, 0.0f, 65535, 0};
  size_t sent = 1;
  for (const AckStatus answer :
       {AckStatus::kBadParam, AckStatus::kWrongState, AckStatus::kStorageFailed}) {
    a.cal_set_result = answer;
    t.Inject(MsgType::kCmdCalSet, &bad, sizeof(bad));
    d.Handle(t);
    TEST_ASSERT_EQUAL_HEX8_ARRAY((const uint8_t*)&bad, (const uint8_t*)&a.last_cal, sizeof(bad));
    TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kCmdCalSet, t.SentAck(sent).cmd);
    TEST_ASSERT_EQUAL_UINT8((uint8_t)answer, t.SentAck(sent).status);
    ++sent;
  }
  TEST_ASSERT_EQUAL_UINT32(sent, t.sent_.size());
}

static void test_servo_raw_passes_everything_on() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  CmdServoRaw raw{1, 9268};
  t.Inject(MsgType::kCmdServoRaw, &raw, sizeof(raw));
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT8(1, a.last_servo);
  TEST_ASSERT_EQUAL_UINT16(9268, a.last_raw_angle);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kOk, t.SentAck(0).status);

  a.raw_result = AckStatus::kBadParam;
  raw = {9, 65535};  // stays unsigned
  t.Inject(MsgType::kCmdServoRaw, &raw, sizeof(raw));
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT8(9, a.last_servo);
  TEST_ASSERT_EQUAL_UINT16(65535, a.last_raw_angle);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kBadParam, t.SentAck(1).status);
}

static void test_mount_get_sends_data_then_ack() {
  MockActions a;
  a.mount = MountData{1, kStored, 7.5f, 612.5f};
  CommandDispatcher d(a);
  for (const bool usb : {true, false}) {
    MockTransport t(usb);
    // What a command without payload carries is ignored.
    t.Inject(MsgType::kCmdMountGet, "xyz", usb ? 0 : 3);
    d.Handle(t);
    TEST_ASSERT_EQUAL_UINT32(2, t.sent_.size());
    TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kMountData, (uint8_t)t.SentType(0));
    TEST_ASSERT_EQUAL_UINT32(sizeof(MountData) + FRAME_OVERHEAD, t.sent_[0].size());
    TEST_ASSERT_EQUAL_HEX8_ARRAY((const uint8_t*)&a.mount, &t.sent_[0][5], sizeof(MountData));
    TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kAck, (uint8_t)t.SentType(1));
    TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kCmdMountGet, t.SentAck(1).cmd);
    TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kOk, t.SentAck(1).status);
  }
}

static void test_mount_set_passes_everything_on() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  size_t sent = 0;
  const CmdMountSet good{1, 8.0f, 400.0f}, bad{200, -3.0f, 1e9f};
  for (const AckStatus answer : {AckStatus::kOk,
                                 AckStatus::kBadParam,
                                 AckStatus::kWrongState,
                                 AckStatus::kBusy,
                                 AckStatus::kStorageFailed}) {
    const CmdMountSet& set = answer == AckStatus::kBadParam ? bad : good;
    a.mount_set_result = answer;
    t.Inject(MsgType::kCmdMountSet, &set, sizeof(set));
    d.Handle(t);
    TEST_ASSERT_EQUAL_HEX8_ARRAY((const uint8_t*)&set, (const uint8_t*)&a.last_mount, sizeof(set));
    TEST_ASSERT_EQUAL_HEX8((uint8_t)MsgType::kCmdMountSet, t.SentAck(sent).cmd);
    TEST_ASSERT_EQUAL_UINT8((uint8_t)answer, t.SentAck(sent).status);
    ++sent;
  }
  TEST_ASSERT_EQUAL_UINT32(sent, t.sent_.size());
  TEST_ASSERT_EQUAL_INT(sent, a.mount_set_calls);
}

static void test_calibration_commands_check_their_length() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  const uint8_t payload[MAX_PAYLOAD] = {};
  const struct {
    MsgType type;
    uint8_t len;
  } commands[] = {{MsgType::kCmdCalGet, sizeof(CmdCalGet)},
                  {MsgType::kCmdCalSet, sizeof(CmdCalSet)},
                  {MsgType::kCmdServoRaw, sizeof(CmdServoRaw)},
                  {MsgType::kCmdMountSet, sizeof(CmdMountSet)}};
  for (const auto& c : commands) {
    for (const int len : {c.len - 1, c.len + 1}) {
      t.sent_.clear();
      t.Inject(c.type, payload, static_cast<uint8_t>(len));
      d.Handle(t);
      TEST_ASSERT_EQUAL_UINT32(1, t.sent_.size());
      TEST_ASSERT_EQUAL_HEX8((uint8_t)c.type, t.SentAck(0).cmd);
      TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kBadParam, t.SentAck(0).status);
    }
  }
  TEST_ASSERT_EQUAL_INT(0, a.cal_set_calls);
  TEST_ASSERT_EQUAL_INT(0, a.raw_calls);
  TEST_ASSERT_EQUAL_INT(0, a.mount_set_calls);
}

static void test_unknown_command_nacked() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  t.Inject(static_cast<MsgType>(0x3F), nullptr, 0);
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kUnknownCmd, t.SentAck(0).status);
}

static void test_wrong_payload_length_bad_param() {
  MockActions a;
  CommandDispatcher d(a);
  MockTransport t(true);
  uint8_t short_payload[2] = {0, 0};
  t.Inject(MsgType::kCmdPidSet, short_payload, sizeof(short_payload));
  d.Handle(t);
  TEST_ASSERT_EQUAL_UINT8((uint8_t)AckStatus::kBadParam, t.SentAck(0).status);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_ping_acked);
  RUN_TEST(test_arm_requires_magic);
  RUN_TEST(test_arm_wrong_state_propagates);
  RUN_TEST(test_deploy_test_requires_magic);
  RUN_TEST(test_log_commands_refused_on_radio);
  RUN_TEST(test_pid_get_sends_gains_then_ack);
  RUN_TEST(test_servo_and_jog_params);
  RUN_TEST(test_cal_get_sends_data_then_ack);
  RUN_TEST(test_cal_get_refused_sends_only_ack);
  RUN_TEST(test_cal_set_passes_everything_on);
  RUN_TEST(test_servo_raw_passes_everything_on);
  RUN_TEST(test_mount_get_sends_data_then_ack);
  RUN_TEST(test_mount_set_passes_everything_on);
  RUN_TEST(test_calibration_commands_check_their_length);
  RUN_TEST(test_unknown_command_nacked);
  RUN_TEST(test_wrong_payload_length_bad_param);
  return UNITY_END();
}
