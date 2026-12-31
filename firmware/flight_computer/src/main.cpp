// Ember flight computer — flight application.
//
// Boot order and error handling follow .claude/docs/safety.md: pyro lines are
// safed before anything else, the servo calibrations and the kind of nozzle
// mount are read next, so that the first command to every servo is already the
// right one (the calibrated STOWED angle for the deploy servo), and every fatal
// path lands in SafeState() (gimbal centered, chute stowed unless already
// deployed, ERROR indicated).
//
// Loop architecture: the LSM6DSR gyro-DRDY interrupt only sets a flag; all
// SPI happens in loop(). Attitude updates run at the IMU ODR (6.66 kHz),
// control at 1 kHz, baro at 50 Hz (INT pin), SD draining and telemetry at
// their own dividers. loop() itself stays thin — subsystems live in src/.

#include <Arduino.h>

#include "actuators/calibration.h"
#include "actuators/calibration_store.h"
#include "actuators/servos.h"
#include "app/builtin_tests.h"
#include "comms/commands.h"
#include "comms/rf24_transport.h"
#include "comms/telemetry.h"
#include "comms/usb_transport.h"
#include "control/attitude_filter.h"
#include "control/pid_controller.h"
#include "drivers/bmp388.h"
#include "drivers/imu_mounting.h"
#include "drivers/lsm6dsr.h"
#include "flight/detect.h"
#include "flight/state_machine.h"
#include "log/sd_logger.h"
#include "pins.h"
#include "protocol.h"
#include "status/indicators.h"
#include "status/power.h"

namespace {

// --- Subsystems -----------------------------------------------------------

drivers::Bmp388 g_baro(pins::CS_BARO);
drivers::Lsm6dsr g_imu(pins::CS_IMU);
actuators::DeployServo g_deploy;
actuators::GimbalServos g_gimbal;
ctrl::MahonyFilter g_filter;
ctrl::PidController g_controller;
flight::FlightStateMachine g_fsm;
flight::LaunchDetector g_launch;
flight::BurnoutDetector g_burnout;
flight::ApogeeDetector g_apogee;
flight::LandedDetector g_landed;
logging::SdLogger g_logger;
status::Indicators g_indicators;
status::Power g_power;
comms::UsbTransport g_usb;
comms::Rf24Transport g_radio;

// --- Shared state ---------------------------------------------------------

volatile bool g_imu_drdy = false;
void ImuDrdyIsr() {
  g_imu_drdy = true;
}

struct {
  drivers::ImuSample imu{};
  float quat[4] = {1, 0, 0, 0};
  float accel_mag = 0.0f;
  float gyro_mag = 0.0f;

  float ground_pressure_pa = 101325.0f;
  float pressure_pa = 0.0f;
  float temperature_c = 0.0f;
  float alt_m = 0.0f;
  float vz_mps = 0.0f;
  bool baro_ok = false;
  bool imu_ok = false;
  bool radio_ok = false;

  ctrl::GimbalCmd gimbal_cmd{};  // controller output (pre-slew), for logging
  float jog_x_deg = 0.0f;        // ground-test jog targets (IDLE only)
  float jog_y_deg = 0.0f;
  bool jog_active = false;  // set by jog/servo-test commands; cleared on arm

  status::Rails rails{};
  uint16_t log_seq = 0;
  uint32_t loop_us_max = 0;
  uint8_t radio_hz = 20;
  bool status_requested = false;
  uint32_t deploy_test_restow_ms = 0;  // 0 = no pending restow
} g_state;

// The nozzle mount and the servo calibrations by CalSlot(), which has one of J6
// and J7 for each kind of mount: what the EEPROM holds, or else the defaults.
// The servos use those of the present mount.
struct {
  actuators::Mount mount = actuators::kDefaultMount;
  bool mount_stored = false;
  actuators::ServoCal cal[actuators::kCalSlots] = {};
  bool cal_stored[actuators::kCalSlots] = {};
} g_setup;

bool Armed() {
  const auto s = g_fsm.state();
  return s != proto::FlightState::kIdle && s != proto::FlightState::kError;
}

bool TvcActive() {
  const auto s = g_fsm.state();
  return s == proto::FlightState::kBoost || s == proto::FlightState::kCoast;
}

uint8_t Flags() {
  uint8_t f = 0;
  if (Armed())
    f |= proto::kFlagArmed;
  if (!g_deploy.stowed())  // by a release, but just as much by a test on the ground
    f |= proto::kFlagDeployed;
  if (g_logger.card_ok())
    f |= proto::kFlagSdOk;
  if (g_state.rails.vbatt > 1.0f && g_state.rails.vbatt < status::Power::kLowBattV)
    f |= proto::kFlagLowBatt;
  if (!g_state.baro_ok || !g_state.imu_ok)
    f |= proto::kFlagSensorErr;
  if (TvcActive())
    f |= proto::kFlagTvcActive;
  return f;
}

// Deploy preconditions — evaluated by DeployServo::Release immediately before
// the servo write (safety.md), reading live state.
bool DeployFlightPrecondition() {
  return g_fsm.state() == proto::FlightState::kDescent;
}
bool DeployGroundTestPrecondition() {
  return g_fsm.state() == proto::FlightState::kIdle;
}

// --- Servo calibration and nozzle mount ---------------------------------------

// Of a servo on the present mount.
uint8_t CurrentSlot(uint8_t servo) {
  return actuators::CalSlot(g_setup.mount.kind, servo);
}

void ApplyCal(uint8_t servo) {
  const actuators::ServoCal& cal = g_setup.cal[CurrentSlot(servo)];
  if (servo == actuators::kServoDeploy)
    g_deploy.SetCalibration(cal);
  else
    g_gimbal.SetCalibration(servo - actuators::kServoJ6, cal);
}

// Also ends raw holds of J6 and J7 and centers the nozzle.
void ApplyMount() {
  g_controller.SetLimit(g_setup.mount.limit_deg);
  g_gimbal.SetMount(g_setup.mount,
                    g_setup.cal[CurrentSlot(actuators::kServoJ6)],
                    g_setup.cal[CurrentSlot(actuators::kServoJ7)]);
}

// What has no valid record keeps its default.
void LoadSetup() {
  const auto load = [](uint8_t kind, uint8_t servo) {
    const uint8_t slot = actuators::CalSlot(kind, servo);
    g_setup.cal[slot] = actuators::DefaultCal(kind, servo);
    g_setup.cal_stored[slot] = actuators::LoadCal(slot, &g_setup.cal[slot]);
  };
  load(actuators::kMountXy, actuators::kServoDeploy);  // the same with every mount
  for (uint8_t kind = 0; kind < actuators::kMountKinds; ++kind) {
    load(kind, actuators::kServoJ6);
    load(kind, actuators::kServoJ7);
  }
  g_setup.mount_stored = actuators::LoadMount(&g_setup.mount);
  ApplyCal(actuators::kServoDeploy);
  ApplyMount();
}

// Motion-guarded, non-blocking gyro bias calibration. The old blocking
// boot-time cal silently captured garbage if the board was being handled
// during the 2 s window (seen on the bench: a ~25 deg/s phantom bias held the
// attitude ~25 deg off gravity). This version restarts the window whenever
// the gyro shows motion and only applies a bias measured fully at rest.
// Runs at boot and again on CMD_ALT_ZERO (pre-flight, vehicle on the pad).
struct GyroBiasCal {
  static constexpr float kMotionRps = 0.05f;  // ~3 deg/s aborts the window
  static constexpr uint32_t kWindowMs = 2000;
  static constexpr int kMinSamples = 1000;

  bool active = false;
  uint32_t window_start_ms = 0;
  float sum[3] = {0, 0, 0};
  int n = 0;

  void Start() {
    active = true;
    Restart();
  }

  void Restart() {
    window_start_ms = millis();
    sum[0] = sum[1] = sum[2] = 0;
    n = 0;
  }

  // Feed body-frame, un-bias-subtracted gyro from the DRDY path.
  void Feed(const float gyro_rps[3], float gyro_mag) {
    if (!active)
      return;
    if (gyro_mag > kMotionRps) {
      Restart();  // board moved — measurement void, try again
      return;
    }
    for (int i = 0; i < 3; ++i)
      sum[i] += gyro_rps[i];
    ++n;
    if (millis() - window_start_ms >= kWindowMs) {
      if (n >= kMinSamples) {
        const float bias[3] = {sum[0] / n, sum[1] / n, sum[2] / n};
        g_filter.SetGyroBias(bias);
        active = false;
      } else {
        Restart();  // too few samples (loop starved) — retry
      }
    }
  }
};
GyroBiasCal g_bias_cal;

// --- Log download over USB (IDLE only, streamed a few chunks per loop) -----

struct LogTransfer {
  bool active = false;
  FsFile file;
  uint16_t index = 0;
  uint16_t seq = 0;
  uint32_t crc = 0;

  void Service() {
    if (!active)
      return;
    for (int i = 0; i < 4 && active; ++i) {
      proto::LogChunk chunk{};
      chunk.index = index;
      chunk.seq = seq;
      const int n = file.read(chunk.data, proto::kLogChunkData);
      if (n > 0) {
        // Frame length carries the true chunk size for the final short chunk.
        uint8_t buf[proto::MAX_FRAME];
        const size_t len =
            proto::EncodeFrame(proto::MsgType::kLogChunk, &chunk, static_cast<uint8_t>(4 + n), buf);
        g_usb.SendFrame(buf, len);
        for (int b = 0; b < n; ++b)
          UpdateCrc(chunk.data[b]);
        ++seq;
      }
      if (n < static_cast<int>(proto::kLogChunkData)) {
        proto::LogEnd end{index, crc ^ 0xFFFFFFFFu};
        g_usb.Send(proto::MsgType::kLogEnd, end);
        file.close();
        active = false;
      }
    }
  }

  bool Start(const char* name, uint16_t idx) {
    if (!file.open(name, O_RDONLY))
      return false;
    index = idx;
    seq = 0;
    crc = 0xFFFFFFFFu;
    active = true;
    return true;
  }

private:
  // CRC-32 (zlib), bitwise — log transfer is not rate-critical.
  void UpdateCrc(uint8_t byte) {
    crc ^= byte;
    for (int k = 0; k < 8; ++k)
      crc = (crc >> 1) ^ (0xEDB88320u & (~(crc & 1) + 1));
  }
};
LogTransfer g_log_transfer;

// --- Built-in component tests (GUI test pane) ------------------------------

app::BuiltinTests g_tests(app::BuiltinTests::Deps{&g_baro,
                                                  &g_imu,
                                                  &g_logger,
                                                  &g_gimbal,
                                                  &g_power,
                                                  &g_state.radio_ok,
                                                  &g_state.imu_ok,
                                                  &g_state.baro_ok,
                                                  &g_state.accel_mag,
                                                  &g_state.gyro_mag});

void SendTestResult(comms::Transport& t, uint8_t id, uint8_t verdict, const char* detail) {
  proto::TestResult r{};
  r.test_id = id;
  r.verdict = verdict;
  strncpy(r.detail, detail, sizeof(r.detail) - 1);
  t.Send(proto::MsgType::kTestResult, r);
}

// --- Command handling ------------------------------------------------------

class AppActions : public comms::CommandActions {
public:
  comms::Transport* reply_to = nullptr;  // set by the dispatch loop

  proto::AckStatus Arm() override {
    if (g_fsm.state() != proto::FlightState::kIdle)
      return proto::AckStatus::kWrongState;
    if (!g_state.imu_ok || !g_state.baro_ok)
      return proto::AckStatus::kWrongState;
    // Nothing from here on can fail: a refused arm has changed nothing.
    g_tests.StopGimbalSweep("stopped by arming");
    g_launch.Reset();
    g_burnout.Reset();
    g_apogee.Reset();
    g_landed.Reset();
    g_controller.Reset();
    EndJog();
    g_gimbal.Center();  // ends raw holds, too
    // Whatever a ground test has left behind, the chute flies stowed.
    g_state.deploy_test_restow_ms = 0;
    g_deploy.Stow();
    g_fsm.ExternalArm();
    g_logger.StartLogging();
    return proto::AckStatus::kOk;
  }

  proto::AckStatus Disarm() override {
    const auto s = g_fsm.state();
    if (s == proto::FlightState::kIdle)
      return proto::AckStatus::kOk;  // already safe
    if (s == proto::FlightState::kError) {
      g_fsm.GroundReset();
      return proto::AckStatus::kOk;
    }
    if (s != proto::FlightState::kArmed && s != proto::FlightState::kLanded)
      return proto::AckStatus::kWrongState;  // never mid-flight
    flight::FsmInput in{};
    in.disarm_request = true;
    if (s == proto::FlightState::kLanded)
      g_fsm.GroundReset();
    else
      g_fsm.Update(in, 0.0f);
    g_logger.StopLogging();
    return proto::AckStatus::kOk;
  }

  proto::AckStatus DeployTest() override {
    if (g_fsm.state() != proto::FlightState::kIdle)
      return proto::AckStatus::kWrongState;
    if (!g_deploy.Release(DeployGroundTestPrecondition))
      return proto::AckStatus::kWrongState;
    g_state.deploy_test_restow_ms = millis() + 3000;
    return proto::AckStatus::kOk;
  }

  proto::AckStatus ServoTest(uint8_t servo, int16_t angle_cdeg) override {
    if (g_fsm.state() != proto::FlightState::kIdle)
      return proto::AckStatus::kWrongState;
    const float deg = angle_cdeg / proto::kCenti;
    switch (servo) {
      case actuators::kServoDeploy:
        g_deploy.TestAngle(deg);
        return proto::AckStatus::kOk;
      case actuators::kServoJ6:
      case actuators::kServoJ7: {
        // Not of the servo but of the nozzle, in x or in y, with either mount.
        if (g_tests.gimbal_sweeping())
          return proto::AckStatus::kBusy;
        const bool x_axis = servo == actuators::kServoJ6;
        g_gimbal.EndHold(x_axis ? 0 : 1);
        (x_axis ? g_state.jog_x_deg : g_state.jog_y_deg) = deg;
        g_state.jog_active = true;
        return proto::AckStatus::kOk;
      }
      default:
        return proto::AckStatus::kBadParam;
    }
  }

  // For finding a calibration: unlike ServoTest, this is always an angle of the
  // servo, for J6 and J7 past the limit of the mount and not slewed. The limits
  // of the servo itself hold.
  proto::AckStatus ServoRaw(uint8_t servo, uint16_t angle_cdeg) override {
    if (g_fsm.state() != proto::FlightState::kIdle)
      return proto::AckStatus::kWrongState;
    if (servo >= actuators::kServoCount)
      return proto::AckStatus::kBadParam;
    const actuators::ServoCal& cal = g_setup.cal[CurrentSlot(servo)];
    if (angle_cdeg < cal.low_cdeg || angle_cdeg > cal.high_cdeg)
      return proto::AckStatus::kBadParam;
    const float deg = angle_cdeg / proto::kCenti;
    if (servo == actuators::kServoDeploy) {
      g_state.deploy_test_restow_ms = 0;  // it would end the hold
      g_deploy.TestAngle(deg);
      return proto::AckStatus::kOk;
    }
    if (g_tests.gimbal_sweeping())
      return proto::AckStatus::kBusy;
    g_gimbal.HoldRaw(servo - actuators::kServoJ6, deg);
    return proto::AckStatus::kOk;
  }

  proto::AckStatus GetCal(uint8_t servo, proto::CalData* out) override {
    if (servo >= actuators::kServoCount)
      return proto::AckStatus::kBadParam;
    const uint8_t slot = CurrentSlot(servo);
    const actuators::ServoCal& cal = g_setup.cal[slot];
    const uint8_t flags = g_setup.cal_stored[slot] ? proto::kStored : 0;
    *out = {servo, flags, cal.a, cal.b, cal.c, cal.low_cdeg, cal.high_cdeg};
    return proto::AckStatus::kOk;
  }

  proto::AckStatus SetCal(const proto::CmdCalSet& cmd) override {
    if (g_fsm.state() != proto::FlightState::kIdle)
      return proto::AckStatus::kWrongState;
    actuators::ServoCal cal{cmd.a, cmd.b, cmd.c, cmd.low_cdeg, cmd.high_cdeg};
    if (!actuators::ValidCal(cmd.servo, cal))
      return proto::AckStatus::kBadParam;
    if (cmd.servo == actuators::kServoDeploy)
      cal.c = 0.0f;  // it has none
    const uint8_t slot = CurrentSlot(cmd.servo);
    g_setup.cal[slot] = cal;
    ApplyCal(cmd.servo);
    g_setup.cal_stored[slot] = actuators::StoreCal(slot, cal);
    return g_setup.cal_stored[slot] ? proto::AckStatus::kOk : proto::AckStatus::kStorageFailed;
  }

  proto::AckStatus GetMount(proto::MountData* out) override {
    const actuators::Mount& mount = g_setup.mount;
    const uint8_t flags = g_setup.mount_stored ? proto::kStored : 0;
    *out = {mount.kind, flags, mount.limit_deg, mount.turn_dps};
    return proto::AckStatus::kOk;
  }

  proto::AckStatus SetMount(const proto::CmdMountSet& cmd) override {
    if (g_fsm.state() != proto::FlightState::kIdle)
      return proto::AckStatus::kWrongState;
    const actuators::Mount mount{cmd.kind, cmd.limit_deg, cmd.turn_dps};
    if (!actuators::ValidMount(mount))
      return proto::AckStatus::kBadParam;
    if (g_tests.gimbal_sweeping())
      return proto::AckStatus::kBusy;
    EndJog();
    g_setup.mount = mount;
    ApplyMount();
    g_setup.mount_stored = actuators::StoreMount(mount);
    return g_setup.mount_stored ? proto::AckStatus::kOk : proto::AckStatus::kStorageFailed;
  }

  proto::AckStatus GimbalJog(int16_t x_cdeg, int16_t y_cdeg) override {
    if (g_fsm.state() != proto::FlightState::kIdle)
      return proto::AckStatus::kWrongState;
    if (g_tests.gimbal_sweeping())
      return proto::AckStatus::kBusy;
    g_gimbal.EndHold(0);
    g_gimbal.EndHold(1);
    g_state.jog_x_deg = x_cdeg / proto::kCenti;
    g_state.jog_y_deg = y_cdeg / proto::kCenti;
    g_state.jog_active = true;
    return proto::AckStatus::kOk;
  }

  proto::AckStatus AltZero() override {
    if (Armed())
      return proto::AckStatus::kWrongState;
    if (!g_state.baro_ok)
      return proto::AckStatus::kBusy;
    g_state.ground_pressure_pa = g_state.pressure_pa;
    g_apogee.Reset();
    g_bias_cal.Start();  // vehicle is on the pad and still — refresh gyro bias too
    return proto::AckStatus::kOk;
  }

  proto::AckStatus SetTelemRate(uint8_t hz) override {
    if (hz < 1 || hz > 50)
      return proto::AckStatus::kBadParam;
    g_state.radio_hz = hz;
    return proto::AckStatus::kOk;
  }

  proto::AckStatus SetPid(const proto::CmdPidSet& g) override {
    if (g.axis > 1)
      return proto::AckStatus::kBadParam;
    g_controller.SetGains(g.axis, g.kp, g.ki, g.kd);
    return proto::AckStatus::kOk;
  }

  proto::AckStatus GetPid(uint8_t axis, proto::PidGains* out) override {
    if (axis > 1)
      return proto::AckStatus::kBadParam;
    out->axis = axis;
    g_controller.GetGains(axis, &out->kp, &out->ki, &out->kd);
    return proto::AckStatus::kOk;
  }

  proto::AckStatus RequestStatus() override {
    g_state.status_requested = true;
    return proto::AckStatus::kOk;
  }

  proto::AckStatus StartLogList() override {
    if (Armed() || !g_logger.card_ok())
      return proto::AckStatus::kWrongState;
    uint16_t index = 0;
    char name[16];
    for (int i = 0; i < 1000; ++i) {
      snprintf(name, sizeof(name), "flight%03d.bin", i);
      FsFile f = g_logger.fs().open(name, O_RDONLY);
      if (!f)
        continue;
      proto::LogInfo info{};
      info.index = index++;
      info.size_bytes = f.size();
      strncpy(info.name, name, sizeof(info.name) - 1);
      g_usb.Send(proto::MsgType::kLogInfo, info);
      f.close();
    }
    return proto::AckStatus::kOk;
  }

  proto::AckStatus StartLogRead(uint16_t index) override {
    if (Armed() || !g_logger.card_ok())
      return proto::AckStatus::kWrongState;
    if (g_log_transfer.active)
      return proto::AckStatus::kBusy;
    // Index maps in the same existence order as StartLogList.
    uint16_t seen = 0;
    char name[16];
    for (int i = 0; i < 1000; ++i) {
      snprintf(name, sizeof(name), "flight%03d.bin", i);
      FsFile f = g_logger.fs().open(name, O_RDONLY);
      if (!f)
        continue;
      f.close();
      if (seen == index) {
        return g_log_transfer.Start(name, index) ? proto::AckStatus::kOk : proto::AckStatus::kBusy;
      }
      ++seen;
    }
    return proto::AckStatus::kBadParam;
  }

  proto::AckStatus RunTest(uint8_t id) override {
    if (Armed() || reply_to == nullptr)
      return proto::AckStatus::kWrongState;
    // Actuator tests additionally require IDLE (not ERROR): they move things.
    if (id >= app::kTestGimbalSweep && g_fsm.state() != proto::FlightState::kIdle)
      return proto::AckStatus::kWrongState;
    const proto::AckStatus status = g_tests.Start(id, *reply_to);
    if (status == proto::AckStatus::kOk && id == app::kTestGimbalSweep) {
      // The sweep has the nozzle to itself; a jog or a raw hold would fight it.
      EndJog();
      g_gimbal.Center();
    }
    return status;
  }

  // Contract note (mirrored in ground_station/docs/protocol.md): the test
  // list is delivered as one TestResult per test with verdict=2 (skip) and
  // the name in detail, followed by the Ack. The deploy-servo cycle is not a
  // runnable test id — it stays behind CMD_DEPLOY_TEST (magic + confirm).
  proto::AckStatus ListTests() override {
    if (reply_to == nullptr)
      return proto::AckStatus::kWrongState;
    for (uint8_t i = 0; i < app::kTestCount; ++i) {
      SendTestResult(*reply_to, i, 2, app::TestName(i));
    }
    return proto::AckStatus::kOk;
  }

private:
  static void EndJog() {
    g_state.jog_x_deg = g_state.jog_y_deg = 0.0f;
    g_state.jog_active = false;
  }
};

AppActions g_actions;
comms::CommandDispatcher g_dispatcher(g_actions);

// --- Transitions -----------------------------------------------------------

void OnTransition(proto::FlightState from, proto::FlightState to, void*) {
  (void)from;
  switch (to) {
    case proto::FlightState::kApogee:
      g_gimbal.Center();
      break;
    case proto::FlightState::kDescent:
      // The recovery event. Precondition re-checked at the write.
      g_deploy.Release(DeployFlightPrecondition);
      break;
    case proto::FlightState::kLanded:
      g_logger.StopLogging();
      break;
    case proto::FlightState::kError:
      g_gimbal.Center();
      if (!g_deploy.released())
        g_deploy.Stow();
      g_logger.StopLogging();
      break;
    default:
      break;
  }
}

// --- Boot ------------------------------------------------------------------

void PyroSafe() {
  // safety.md: LOW before pinMode so the lines never float high, first thing.
  for (uint8_t p : {pins::FIRE_1, pins::ARM_1, pins::FIRE_2, pins::ARM_2}) {
    digitalWrite(p, LOW);
    pinMode(p, OUTPUT);
    digitalWrite(p, LOW);
  }
}

void CaptureGroundPressure() {
  float sum = 0;
  int n = 0;
  const uint32_t t0 = millis();
  while (millis() - t0 < 1000) {
    if (digitalReadFast(pins::INT_BARO) || g_baro.DataReady()) {
      drivers::BaroSample s{};
      if (g_baro.ReadSample(&s)) {
        sum += s.pressure_pa;
        ++n;
      }
      delay(21);  // one 50 Hz period
    }
  }
  if (n > 10)
    g_state.ground_pressure_pa = sum / n;
}

}  // namespace

void setup() {
  PyroSafe();

  // Recovery-critical actuators to safe positions before anything can fail. The
  // calibrations and the mount come first: without them "stowed" and "centered"
  // could be anywhere.
  LoadSetup();
  g_deploy.Begin();  // commands STOWED
  g_gimbal.Begin();  // centers the nozzle
  g_indicators.Begin();
  g_indicators.PlayBootMelody();
  g_power.Begin();
  g_usb.Begin();

  SPI.begin();
  pinMode(pins::INT_BARO, INPUT);
  pinMode(pins::INT_IMU_1, INPUT);

  g_state.imu_ok = g_imu.Begin();
  g_state.baro_ok = g_baro.Begin();
  g_logger.Begin();                    // no card is non-fatal; kFlagSdOk stays clear
  g_state.radio_ok = g_radio.Begin();  // no radio is non-fatal; USB still works

  g_fsm.SetTransitionCallback(OnTransition, nullptr);

  if (g_state.imu_ok) {
    g_bias_cal.Start();  // applied by the DRDY path once 2 s of stillness accrue
    attachInterrupt(digitalPinToInterrupt(pins::INT_IMU_1), ImuDrdyIsr, RISING);
    // DRDY is latched: if a sample landed before attachInterrupt, INT1 is
    // already high and no rising edge will ever come. Prime one read so the
    // latch clears and subsequent samples generate edges.
    g_imu_drdy = true;
  }
  if (g_state.baro_ok)
    CaptureGroundPressure();

  if (!g_state.imu_ok || !g_state.baro_ok) {
    flight::FsmInput in{};
    in.sensor_fatal = true;
    g_fsm.Update(in, 0.0f);  // -> ERROR; indicators show it, GUI can query
  }
}

void loop() {
  static elapsedMicros s_loop_timer;
  static elapsedMicros s_control_timer;
  static elapsedMillis s_usb_telem_timer;
  static elapsedMillis s_radio_telem_timer;
  static elapsedMillis s_servo_telem_timer;
  static elapsedMillis s_status_timer;
  static elapsedMillis s_indicator_timer;
  static elapsedMillis s_imu_read_timer;
  static float s_prev_alt = 0.0f;
  static uint32_t s_last_baro_us = 0;

  s_loop_timer = 0;

  // -- IMU / attitude at ODR ------------------------------------------------
  if (g_imu_drdy) {
    g_imu_drdy = false;
    s_imu_read_timer = 0;
    g_imu.ReadSample(&g_state.imu);
    // Sensor -> body frame (single remap point; see drivers/imu_mounting.h).
    drivers::ImuToBody(g_state.imu.accel_mps2);
    drivers::ImuToBody(g_state.imu.gyro_rps);
    drivers::ImuToBodyRaw(g_state.imu.raw_accel);
    drivers::ImuToBodyRaw(g_state.imu.raw_gyro);
    static elapsedMicros s_imu_dt;
    const float dt = min(static_cast<uint32_t>(s_imu_dt), 10000u) * 1e-6f;
    s_imu_dt = 0;
    g_filter.Update(g_state.imu.gyro_rps, g_state.imu.accel_mps2, dt);
    g_filter.quat(g_state.quat);
    const auto& a = g_state.imu.accel_mps2;
    const auto& g = g_state.imu.gyro_rps;
    g_state.accel_mag = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    g_state.gyro_mag = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    g_bias_cal.Feed(g_state.imu.gyro_rps, g_state.gyro_mag);
  }

  // DRDY stall watchdog: a missed edge with the latch high would freeze the
  // attitude path forever. If no read happened for 10 ms and INT1 sits high
  // (data waiting), force a read — clearing the latch re-arms the edges.
  if (g_state.imu_ok && s_imu_read_timer >= 10 && digitalReadFast(pins::INT_IMU_1)) {
    g_imu_drdy = true;
  }

  // -- Baro at 50 Hz (INT pin, status-poll fallback) -------------------------
  if (g_state.baro_ok && digitalReadFast(pins::INT_BARO)) {
    drivers::BaroSample s{};
    if (g_baro.ReadSample(&s)) {
      g_state.pressure_pa = s.pressure_pa;
      g_state.temperature_c = s.temperature_c;
      const float alt = bmp388::PressureToAltitude(s.pressure_pa, g_state.ground_pressure_pa);
      const uint32_t now_us = micros();
      const float dt = (now_us - s_last_baro_us) * 1e-6f;
      if (s_last_baro_us != 0 && dt > 1e-3f && dt < 1.0f) {
        // Light low-pass on the derivative; good enough for apogee detection.
        g_state.vz_mps += 0.25f * ((alt - s_prev_alt) / dt - g_state.vz_mps);
      }
      s_last_baro_us = now_us;
      s_prev_alt = alt;
      g_state.alt_m = alt;
    }
  }

  // -- Control + FSM + logging at 1 kHz -------------------------------------
  if (s_control_timer >= 1000) {
    const float dt = min(static_cast<uint32_t>(s_control_timer), 5000u) * 1e-6f;
    s_control_timer = 0;

    const auto state = g_fsm.state();

    // Detectors, gated by state like the flight tests do.
    flight::FsmInput in{};
    if (state == proto::FlightState::kArmed) {
      in.launch_detected = g_launch.Update(g_state.accel_mag, dt);
    } else if (state == proto::FlightState::kBoost) {
      in.burnout_detected = g_burnout.Update(g_state.imu.accel_mps2[2], dt);
    }
    if (state == proto::FlightState::kBoost || state == proto::FlightState::kCoast) {
      in.apogee_detected = g_apogee.Update(g_state.alt_m, g_state.vz_mps);
    } else if (state == proto::FlightState::kDescent) {
      in.landed_detected = g_landed.Update(g_state.alt_m, g_state.gyro_mag, dt);
    }
    g_fsm.Update(in, dt);

    // TVC
    if (TvcActive()) {
      ctrl::CtrlInput ci{};
      for (int i = 0; i < 4; ++i)
        ci.quat[i] = g_state.quat[i];
      for (int i = 0; i < 3; ++i) {
        ci.gyro_rps[i] = g_state.imu.gyro_rps[i];
        ci.accel_mps2[i] = g_state.imu.accel_mps2[i];
      }
      ci.alt_m = g_state.alt_m;
      ci.vz_mps = g_state.vz_mps;
      g_state.gimbal_cmd = g_controller.Update(ci, dt);
      g_gimbal.SetDeflection(g_state.gimbal_cmd.x_deg, g_state.gimbal_cmd.y_deg, dt);
    } else if (g_fsm.state() == proto::FlightState::kIdle && g_state.jog_active) {
      g_gimbal.SetDeflection(g_state.jog_x_deg, g_state.jog_y_deg, dt);
    }

    // Log record
    if (g_logger.logging()) {
      logging::LogRecord r{};
      r.magic = logging::kRecordMagic;
      r.seq = g_state.log_seq++;
      r.t_us = micros();
      for (int i = 0; i < 3; ++i) {
        r.raw_accel[i] = g_state.imu.raw_accel[i];
        r.raw_gyro[i] = g_state.imu.raw_gyro[i];
      }
      comms::PackQuat(g_state.quat, r.q_xyz);
      r.press_pa = g_state.pressure_pa;
      r.temp_cC = comms::SaturateI16(g_state.temperature_c * 100.0f);
      r.alt_cm = static_cast<int32_t>(g_state.alt_m * 100.0f);
      r.gimbal_cmd_x_cdeg = comms::PackCentiDeg(g_state.gimbal_cmd.x_deg);
      r.gimbal_cmd_y_cdeg = comms::PackCentiDeg(g_state.gimbal_cmd.y_deg);
      r.vz_cms = comms::SaturateI16(g_state.vz_mps * 100.0f);
      r.state = static_cast<uint8_t>(g_fsm.state());
      r.flags = Flags();
      g_logger.WriteRecord(r);
    }
  }

  // -- Commands (both transports, one dispatcher) ---------------------------
  for (comms::Transport* t :
       {static_cast<comms::Transport*>(&g_usb), static_cast<comms::Transport*>(&g_radio)}) {
    if (t->Poll()) {
      g_actions.reply_to = t;
      g_dispatcher.Handle(*t);
      g_actions.reply_to = nullptr;
    }
  }

  // -- Telemetry ------------------------------------------------------------
  const auto build_fast = [] {
    proto::TelemFast t{};
    t.t_ms = millis();
    comms::PackQuat(g_state.quat, t.q_xyz);
    for (int i = 0; i < 3; ++i)
      t.gyro[i] = comms::PackGyro(g_state.imu.gyro_rps[i]);
    t.gimbal_x = comms::PackCentiDeg(g_gimbal.x_deg());
    t.gimbal_y = comms::PackCentiDeg(g_gimbal.y_deg());
    t.alt_dm = comms::PackDeciMeters(g_state.alt_m);
    t.state = static_cast<uint8_t>(g_fsm.state());
    t.flags = Flags();
    return t;
  };
  const auto build_imu = [] {
    proto::TelemImu t{};
    t.t_ms = millis();
    for (int i = 0; i < 3; ++i)
      t.accel[i] = g_state.imu.raw_accel[i];
    return t;
  };
  if (s_usb_telem_timer >= 20) {  // 50 Hz
    s_usb_telem_timer = 0;
    g_usb.Send(proto::MsgType::kTelemFast, build_fast());
    g_usb.Send(proto::MsgType::kTelemImu, build_imu());
  }
  if (s_radio_telem_timer >= (1000u / g_state.radio_hz)) {
    s_radio_telem_timer = 0;
    g_radio.Send(proto::MsgType::kTelemFast, build_fast());
    g_radio.Send(proto::MsgType::kTelemImu, build_imu());
  }
  if (s_servo_telem_timer >= 100) {  // 10 Hz, not worth the radio's time
    s_servo_telem_timer = 0;
    proto::TelemServo sv{};
    sv.t_ms = millis();
    sv.angle_cdeg[actuators::kServoDeploy] = comms::PackServoDeg(g_deploy.servo_deg());
    sv.held = g_deploy.held() ? 1 << actuators::kServoDeploy : 0;
    for (int i = 0; i < 2; ++i) {
      sv.angle_cdeg[actuators::kServoJ6 + i] = comms::PackServoDeg(g_gimbal.servo_deg(i));
      if (g_gimbal.held(i))
        sv.held |= 1 << (actuators::kServoJ6 + i);
    }
    g_usb.Send(proto::MsgType::kTelemServo, sv);
  }
  if (s_status_timer >= 1000 || g_state.status_requested) {
    s_status_timer = 0;
    g_state.status_requested = false;
    g_state.rails = g_power.Read();
    proto::TelemStatus st{};
    st.t_ms = millis();
    st.vbatt_mV = comms::PackMilliVolts(g_state.rails.vbatt);
    st.v6_mV = comms::PackMilliVolts(g_state.rails.v6);
    st.v5_mV = comms::PackMilliVolts(g_state.rails.v5);
    st.v3_mV = comms::PackMilliVolts(g_state.rails.v3);
    st.temp_cC = comms::SaturateI16(g_state.temperature_c * 100.0f);
    st.vz_cms = comms::SaturateI16(g_state.vz_mps * 100.0f);
    st.alt_max_dm = comms::PackDeciMeters(g_apogee.max_alt_m() > -1e8f ? g_apogee.max_alt_m() : 0);
    st.loop_us_max = static_cast<uint16_t>(min(g_state.loop_us_max, 65535u));
    g_state.loop_us_max = 0;
    st.log_state = g_logger.logging() ? 1 : (g_logger.card_ok() ? 0 : 2);
    st.flags = Flags();
    g_usb.Send(proto::MsgType::kTelemStatus, st);
    g_radio.Send(proto::MsgType::kTelemStatus, st);
  }

  // -- Housekeeping ---------------------------------------------------------
  g_logger.Poll();
  g_log_transfer.Service();
  g_tests.Service();

  if (g_state.deploy_test_restow_ms != 0 && millis() >= g_state.deploy_test_restow_ms) {
    g_state.deploy_test_restow_ms = 0;
    if (g_fsm.state() == proto::FlightState::kIdle)
      g_deploy.Stow();
  }

  if (s_indicator_timer >= 20 && !g_tests.owns_indicators()) {
    s_indicator_timer = 0;
    g_indicators.Update(g_fsm.state(), g_logger.card_ok(), millis());
  }

  const uint32_t loop_us = s_loop_timer;
  if (loop_us > g_state.loop_us_max)
    g_state.loop_us_max = loop_us;
}
