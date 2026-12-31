// Command dispatch: parses complete frames from any transport and calls into
// the application through CommandActions, replying (Ack or typed response) on
// the transport the command arrived on. One handler for both links — a radio
// command follows exactly the same path and safety gates as a USB one.
// Pure — no Arduino.h; unit-tested on native with mock actions/transport.

#pragma once

#include <cstdint>

#include "transport.h"

namespace comms {

// Implemented by the application (main.cpp). Return values become Ack.status.
// Safety-relevant checks (armed state, on-ground) live in the implementation
// and are evaluated at call time, per .claude/docs/safety.md.
class CommandActions {
public:
  virtual ~CommandActions() = default;

  virtual proto::AckStatus Arm() = 0;
  virtual proto::AckStatus Disarm() = 0;
  virtual proto::AckStatus DeployTest() = 0;
  virtual proto::AckStatus ServoTest(uint8_t servo, int16_t angle_cdeg) = 0;
  virtual proto::AckStatus GimbalJog(int16_t x_cdeg, int16_t y_cdeg) = 0;
  virtual proto::AckStatus AltZero() = 0;
  virtual proto::AckStatus SetTelemRate(uint8_t hz) = 0;
  virtual proto::AckStatus SetPid(const proto::CmdPidSet& gains) = 0;
  // On success the dispatcher sends the PidGains frame.
  virtual proto::AckStatus GetPid(uint8_t axis, proto::PidGains* out) = 0;
  // App sends the TelemStatus frame on its own after acking.
  virtual proto::AckStatus RequestStatus() = 0;
  virtual proto::AckStatus StartLogList() = 0;
  virtual proto::AckStatus StartLogRead(uint16_t index) = 0;
  virtual proto::AckStatus RunTest(uint8_t test_id) = 0;
  virtual proto::AckStatus ListTests() = 0;
  // On success the dispatcher sends the CalData frame.
  virtual proto::AckStatus GetCal(uint8_t servo, proto::CalData* out) = 0;
  virtual proto::AckStatus SetCal(const proto::CmdCalSet& cal) = 0;
  virtual proto::AckStatus ServoRaw(uint8_t servo, uint16_t angle_cdeg) = 0;
  // On success the dispatcher sends the MountData frame.
  virtual proto::AckStatus GetMount(proto::MountData* out) = 0;
  virtual proto::AckStatus SetMount(const proto::CmdMountSet& mount) = 0;
};

class CommandDispatcher {
public:
  explicit CommandDispatcher(CommandActions& actions) : actions_(actions) {}

  // Call with a transport whose Poll() just returned true.
  void Handle(Transport& t);

private:
  CommandActions& actions_;
};

}  // namespace comms
