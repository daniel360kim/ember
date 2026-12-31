// The flight computer's main.cpp on a simulated board.
//
// firmware_main.py copies main.cpp into a folder together with this file, and next to it empty
// stand-ins for every header that needs hardware. What those headers would declare is below.
// Everything without hardware access is compiled from the firmware as it is.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>

#include "comms/transport.h"
#include "drivers/bmp388_compensate.h"
#include "protocol.h"

// --- Arduino core ----------------------------------------------------------

static uint64_t now_us = 0;
static void (*imu_interrupt)() = nullptr;

constexpr int LOW = 0, HIGH = 1, INPUT = 0, OUTPUT = 1, RISING = 3;
constexpr int A6 = 20, A7 = 21, A14 = 38, A15 = 39, A16 = 40, A17 = 41;
constexpr int O_RDONLY = 0;

uint32_t micros() {
  return static_cast<uint32_t>(now_us);
}
uint32_t millis() {
  return static_cast<uint32_t>(now_us / 1000);
}
void delay(uint32_t ms) {
  now_us += 1000 * ms;
}
void pinMode(int, int) {}
void digitalWrite(int, int) {}
bool digitalReadFast(int pin);
int digitalPinToInterrupt(int pin) {
  return pin;
}
void attachInterrupt(int, void (*isr)(), int) {
  imu_interrupt = isr;
}
using std::min;

template <uint32_t (*kClock)()>
class Elapsed {
public:
  Elapsed() : start_(kClock()) {}
  Elapsed& operator=(uint32_t value) {
    start_ = kClock() - value;
    return *this;
  }
  operator uint32_t() const {
    return kClock() - start_;
  }

private:
  uint32_t start_;
};
using elapsedMicros = Elapsed<micros>;
using elapsedMillis = Elapsed<millis>;

struct {
  void begin() {}
} SPI;

struct FsFile {
  bool open(const char*, int) {
    return false;
  }
  int read(void*, size_t) {
    return -1;
  }
  void close() {}
  uint32_t size() {
    return 0;
  }
  explicit operator bool() const {
    return false;
  }
};
struct SdFs {
  FsFile open(const char*, int) {
    return {};
  }
};

// --- sensors ---------------------------------------------------------------

static struct {
  float gyro_rps[3];
  float accel_mps2[3];  // body axes, like the gyro
  float pressure_pa;
  bool imu_waits, baro_waits;
} board;

#include "pins.h"

bool digitalReadFast(int pin) {
  return pin == pins::INT_BARO ? board.baro_waits : pin == pins::INT_IMU_1 && board.imu_waits;
}

namespace drivers {
struct BaroSample {
  float pressure_pa;
  float temperature_c;
};
struct Bmp388 {
  explicit Bmp388(int) {}
  bool Begin() {
    return true;
  }
  bool DataReady() {
    return board.baro_waits = true;
  }  // setup() waits a period between samples
  bool ReadSample(BaroSample* s) {
    board.baro_waits = false;
    *s = {board.pressure_pa, 15.0f};
    return true;
  }
};
struct ImuSample {
  float accel_mps2[3];
  float gyro_rps[3];
  int16_t raw_accel[3];
  int16_t raw_gyro[3];
};
struct Lsm6dsr {
  explicit Lsm6dsr(int) {}
  bool Begin() {
    return true;
  }
  void ReadSample(ImuSample* s) {  // the chip is turned by 180 degrees about x, see imu_mounting.h
    board.imu_waits = false;
    for (int i = 0; i < 3; ++i) {
      s->gyro_rps[i] = (i ? -1.0f : 1.0f) * board.gyro_rps[i];
      s->accel_mps2[i] = (i ? -1.0f : 1.0f) * board.accel_mps2[i];
    }
  }
};
}  // namespace drivers

// --- everything that only reports --------------------------------------------

namespace status {
struct Rails {
  float vbatt, v6, v5, v3;
};
struct Power {
  static constexpr float kLowBattV = 6.6f;
  void Begin() {}
  Rails Read() const {
    return {7.4f, 6.0f, 5.0f, 3.3f};
  }
};
struct Indicators {
  void Begin() {}
  void PlayBootMelody() {}
  void Update(proto::FlightState, bool, uint32_t) {}
};
}  // namespace status

namespace logging {
struct LogRecord {
  uint16_t magic, seq;
  uint32_t t_us;
  int16_t raw_accel[3], raw_gyro[3], q_xyz[3];
  float press_pa;
  int16_t temp_cC;
  int32_t alt_cm;
  int16_t gimbal_cmd_x_cdeg, gimbal_cmd_y_cdeg, vz_cms;
  uint8_t state, flags;
};
inline constexpr uint16_t kRecordMagic = 0x4C45;
struct SdLogger {
  bool on = false;
  bool Begin() {
    return true;
  }
  bool StartLogging() {
    return on = true;
  }
  void StopLogging() {
    on = false;
  }
  void WriteRecord(const LogRecord&) {}
  uint32_t Poll() {
    return 0;
  }
  bool card_ok() const {
    return true;
  }
  bool logging() const {
    return on;
  }
  SdFs& fs() {
    static SdFs fs;
    return fs;
  }
};
}  // namespace logging

namespace comms {
struct SilentLink : Transport {
  proto::FrameParser none;
  void SendFrame(const uint8_t*, size_t) override {}
  bool Poll() override {
    return false;
  }
  const proto::FrameParser& parser() const override {
    return none;
  }
  bool IsUsb() const override {
    return true;
  }
};
struct UsbTransport : SilentLink {
  void Begin() {}
};
struct Rf24Transport : SilentLink {
  bool Begin() {
    return true;
  }
};
}  // namespace comms

#include "actuators/calibration_store.h"
#include "actuators/servos.h"

// The servos stand where they are told to, nobody has calibrated them, and the nozzle hangs in
// what it hangs in without a word from the ground station.
namespace actuators {
void ServoOutput::Attach(uint8_t pin) {
  pin_ = pin;
}
void ServoOutput::Write(float deg) {
  angle_deg_ = Clamp(deg, low_deg_, high_deg_);
}
bool LoadCal(uint8_t, ServoCal*) {
  return false;
}
bool LoadMount(Mount*) {
  return false;
}
bool StoreCal(uint8_t, const ServoCal&) {
  return true;
}
bool StoreMount(const Mount&) {
  return true;
}
}  // namespace actuators

namespace app {
enum : uint8_t { kTestGimbalSweep = 8, kTestCount = 11 };
const char* TestName(uint8_t) {
  return "";
}
struct BuiltinTests {
  struct Deps {
    drivers::Bmp388* baro;
    drivers::Lsm6dsr* imu;
    logging::SdLogger* logger;
    actuators::GimbalServos* gimbal;
    status::Power* power;
    bool *radio_ok, *imu_ok, *baro_ok;
    const float *accel_mag, *gyro_mag;
  };
  explicit BuiltinTests(const Deps&) {}
  bool gimbal_sweeping() const {
    return false;
  }
  bool owns_indicators() const {
    return false;
  }
  void StopGimbalSweep(const char*) {}
  proto::AckStatus Start(uint8_t, comms::Transport&) {
    return proto::AckStatus::kOk;
  }
  void Service() {}
};
}  // namespace app

// --- the firmware --------------------------------------------------------------

#include "actuators/servos.cpp"
#include "main.cpp"

// --- the flight -------------------------------------------------------------------

namespace {

constexpr uint64_t kControlUs = 1000;
constexpr double kImuHz = 6660.0, kBaroHz = 50.0;

void Sense(const float* before, const float* after, double share) {
  const auto mix = [&](int i) {
    return static_cast<float>(before[i] + share * (after[i] - before[i]));
  };
  for (int i = 0; i < 3; ++i) {
    board.gyro_rps[i] = mix(i);
    board.accel_mps2[i] = mix(3 + i);
  }
}

float Pressure(float altitude_m) {
  return 101325.0f * std::pow(1.0f - altitude_m / 44330.0f, 1.0f / 0.1902949f);
}

void ImuSample() {
  board.imu_waits = true;
  imu_interrupt();
}

}  // namespace

// Boots, waits on the pad for `pad_s` seconds at the first of the `ticks` readings, arms, and then
// plays the others back, one every `tick_us`. A reading is gyro (3), accelerometer (3), altitude.
// Writes for every tick: state, nozzle x and y in degrees behind the slew limit, the same in servo
// degrees, attitude (w, x, y, z), altitude, climb rate, whether the parachute is released.
extern "C" void board_fly(int ticks, int tick_us, double pad_s, const float* readings, float* log) {
  Sense(readings, readings, 0.0);
  board.pressure_pa = Pressure(0.0f);
  setup();
  loop();
  const uint64_t boot = now_us, ignition = boot + kControlUs * static_cast<uint64_t>(pad_s * 1000);
  for (int64_t sample = 1; now_us < ignition; ++sample) {
    now_us = std::min(ignition, boot + static_cast<uint64_t>(sample * 250));
    if (sample % 80 == 0)
      board.baro_waits = true;
    ImuSample();
    loop();
  }
  g_actions.Arm();

  int64_t imu = 1, control = 1, baro = 0;
  for (int k = 0;; ++k) {
    const float entry[] = {static_cast<float>(g_fsm.state()),
                           g_gimbal.x_deg(),
                           g_gimbal.y_deg(),
                           g_gimbal.servo_deg(0),
                           g_gimbal.servo_deg(1),
                           g_state.quat[0],
                           g_state.quat[1],
                           g_state.quat[2],
                           g_state.quat[3],
                           g_state.alt_m,
                           g_state.vz_mps,
                           static_cast<float>(g_deploy.released())};
    log = std::copy(std::begin(entry), std::end(entry), log);
    if (k + 1 == ticks)
      return;
    const float *before = readings + 7 * k, *after = before + 7;
    const double end_us = static_cast<double>(k + 1) * tick_us;
    for (;;) {
      const double imu_us = imu * 1e6 / kImuHz,
                   control_us = control * static_cast<double>(kControlUs);
      const double next = std::min(imu_us, control_us);
      if (next > end_us + 1e-6)
        break;
      now_us = ignition + static_cast<uint64_t>(std::llround(next));
      if (imu_us <= next) {
        Sense(before, after, imu_us / tick_us - k);
        ImuSample();
        ++imu;
      }
      if (control_us <= next)
        ++control;
      // The simulator's barometer has a new sample at the first tick after a full period.
      const auto due = [&](int tick) { return std::floor(tick * tick_us * 1e-6 * kBaroHz + 1e-6); };
      if (next >= end_us - 1e-6 && baro <= k && due(k + 2) > due(k + 1)) {
        baro = k + 1;
        board.pressure_pa = Pressure(after[6] - readings[6]);
        board.baro_waits = true;
      }
      loop();
    }
  }
}
