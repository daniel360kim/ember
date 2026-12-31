// Built-in component tests exposed to the ground station via CMD_TEST_RUN /
// CMD_TEST_LIST. The runner is non-blocking: Start() sends a "running"
// TestResult and returns immediately (so the command Ack is never delayed);
// Service() advances phased tests from loop() and sends the final verdict.
//
// The deploy-servo cycle is deliberately NOT a runnable test id here — it
// stays behind CMD_DEPLOY_TEST with its magic + confirmation discipline
// (.claude/docs/safety.md). Actuator tests are gated on IDLE by the caller.

#pragma once

#include <Arduino.h>

#include "../actuators/servos.h"
#include "../comms/transport.h"
#include "../drivers/bmp388.h"
#include "../drivers/lsm6dsr.h"
#include "../log/sd_logger.h"
#include "../status/power.h"
#include "pins.h"
#include "protocol.h"

namespace app {

// Test ids, stable across TEST_LIST / TEST_RUN.
enum : uint8_t {
  kTestBaroRead = 0,
  kTestImuRead = 1,
  kTestSdCard = 2,
  kTestRadio = 3,
  kTestRails = 4,
  kTestBaroInt = 5,
  kTestImuInt = 6,
  kTestSdBench = 7,
  kTestGimbalSweep = 8,
  kTestBuzzer = 9,
  kTestLedCycle = 10,
  kTestCount = 11,
};

const char* TestName(uint8_t id);

// True while an LED/buzzer test owns the indicators (main loop must pause
// Indicators::Update so the pattern generator doesn't fight the test).
class BuiltinTests {
public:
  struct Deps {
    drivers::Bmp388* baro;
    drivers::Lsm6dsr* imu;
    logging::SdLogger* logger;
    actuators::GimbalServos* gimbal;
    status::Power* power;
    bool* radio_ok;
    bool* imu_ok;
    bool* baro_ok;
    const float* accel_mag;
    const float* gyro_mag;
  };

  explicit BuiltinTests(const Deps& d) : d_(d) {}

  bool busy() const {
    return active_ >= 0;
  }
  bool gimbal_sweeping() const {
    return active_ == kTestGimbalSweep;
  }
  bool owns_indicators() const {
    return active_ == kTestBuzzer || active_ == kTestLedCycle;
  }

  // Starts test `id`, replying on `t`. Returns an Ack status (kOk if the test
  // started or completed instantly; kBusy if one is already running).
  proto::AckStatus Start(uint8_t id, comms::Transport& t);

  // Ends a gimbal sweep, if one is running, with verdict fail and `why`. The
  // caller decides where the nozzle goes.
  void StopGimbalSweep(const char* why);

  // Advance a phased test; call every loop() iteration.
  void Service();

private:
  void Finish(uint8_t verdict, const char* detail);
  void SendResult(uint8_t id, uint8_t verdict, const char* detail);

  Deps d_;
  comms::Transport* reply_ = nullptr;
  int8_t active_ = -1;
  uint8_t phase_ = 0;
  uint32_t phase_start_ms_ = 0;
  // Scratch for phased tests
  uint32_t last_step_ms_ = 0;
  FsFile bench_file_;
  uint32_t bench_bytes_ = 0;
  uint32_t bench_start_us_ = 0;
  bool int_seen_ = false;
};

}  // namespace app
