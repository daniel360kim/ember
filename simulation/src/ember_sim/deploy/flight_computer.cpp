// The software of the flight computer on a simulated clock, for deploy/firmware.py.
//
// Everything that decides something here is the firmware's own code. That includes main.cpp, which
// cannot be compiled as a whole without the Arduino core: firmware.py cuts out of it the blocks of
// loop() that take a sample of the IMU, one of the barometer and a control tick, and what they
// need. They are included below as main_*.inc, between stand-ins for the hardware and for the
// globals. A test compiles all of main.cpp for a simulated board and checks that both do the same.
//
// The simulator keeps the state of every rocket in its own memory between two ticks, so that it can
// reorder, copy and restart them. EachVariable() therefore has to reach private members of the
// firmware's classes, for which this file is compiled with -fno-access-control.

#include <math.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>
#include <type_traits>

#include "actuators/gimbal_math.h"
#include "control/attitude_filter.h"
#include "control/pid_controller.h"
#include "drivers/bmp388_compensate.h"
#include "drivers/imu_mounting.h"
#include "flight/detect.h"
#include "flight/state_machine.h"
#include "main_head.h"  // the headers of other controllers, kControlPeriodUs

// Types from headers that need the Arduino core.
namespace drivers {
struct ImuSample {
  float accel_mps2[3];
  float gyro_rps[3];
  int16_t raw_accel[3];
  int16_t raw_gyro[3];
};
struct BaroSample {
  float pressure_pa;
  float temperature_c;
};
}  // namespace drivers

namespace status {
struct Rails {
  float vbatt, v6, v5, v3;
};
}  // namespace status

namespace {

using proto::FlightState;
using std::min;

// --- Stand-ins for the hardware ----------------------------------------------------

// On the clock of the simulator, s.
thread_local struct Log {
  float now;
  float entered[8];  // when each state of the flight was entered, -1 if it has not been
  float released;    // when the parachute was released, -1 if it has not been
} log_;

// What the sensors measure next.
thread_local struct Readings {
  float gyro_rps[3];  // body axes, like the accelerometer
  float accel_mps2[3];
  uint32_t imu_dt_us;  // since the last sample
  float pressure_pa;
} next_;

struct Lsm6dsr {
  void ReadSample(drivers::ImuSample* sample) {
    ToChip(next_.gyro_rps, sample->gyro_rps);
    ToChip(next_.accel_mps2, sample->accel_mps2);
  }
  // main.cpp turns the axes of the chip into those of the body. The transpose undoes a rotation.
  static void ToChip(const float (&body)[3], float (&chip)[3]) {
    for (int i = 0; i < 3; ++i) {
      float axis[3] = {};
      axis[i] = 1.0f;
      drivers::ImuToBody(axis);
      chip[i] = axis[0] * body[0] + axis[1] * body[1] + axis[2] * body[2];
    }
  }
};

struct Bmp388 {
  bool ReadSample(drivers::BaroSample* sample) {
    *sample = {next_.pressure_pa, 15.0f};
    return true;
  }
};

struct GimbalServos {
  actuators::SlewLimiter slew_x_, slew_y_;

  void SetDeflection(float x_deg, float y_deg, float dt_s) {
    constexpr float kMax = actuators::kMaxGimbalDeg;
    slew_x_.Update(actuators::Clamp(x_deg, -kMax, kMax), dt_s);
    slew_y_.Update(actuators::Clamp(y_deg, -kMax, kMax), dt_s);
  }
  void Center() {
    slew_x_.Reset();
    slew_y_.Reset();
  }
};

struct DeployServo {
  bool released() const {
    return log_.released >= 0.0f;
  }
  bool Release(bool (*precondition)()) {
    if (!precondition())
      return false;
    log_.released = log_.now;
    return true;
  }
  void Stow() {}
};

struct SdLogger {
  void StopLogging() {}
};

struct GyroBiasCal {  // done before the simulation begins, which knows only what it leaves
  void Feed(const float*, float) {}
};

struct elapsedMicros {  // main.cpp has one inside of a block, to time the samples of the IMU
  operator uint32_t() const {
    return next_.imu_dt_us;
  }
  elapsedMicros& operator=(int) {
    return *this;
  }
};

uint32_t micros() {  // a second after boot when the simulation begins
  return static_cast<uint32_t>(std::llround(1e6 * (1.0 + static_cast<double>(log_.now))));
}

// --- main.cpp ------------------------------------------------------------------------

// Its globals. The rockets take turns with them, and every thread has its own.
thread_local Lsm6dsr g_imu;
thread_local Bmp388 g_baro;
thread_local ctrl::MahonyFilter g_filter;
thread_local flight::FlightStateMachine g_fsm;
thread_local flight::LaunchDetector g_launch;
thread_local flight::BurnoutDetector g_burnout;
thread_local flight::ApogeeDetector g_apogee;
thread_local flight::LandedDetector g_landed;
thread_local GimbalServos g_gimbal;
thread_local DeployServo g_deploy;
thread_local SdLogger g_logger;
thread_local GyroBiasCal g_bias_cal;
thread_local bool g_imu_drdy;
// Static variables of its loop().
thread_local uint32_t s_control_timer;
thread_local uint32_t s_imu_read_timer;
thread_local uint32_t s_last_baro_us;
thread_local float s_prev_alt;

#include "main_controllers.inc"  // g_controller and others, EachController()
#include "main_functions.inc"
#include "main_state.inc"  // g_state

void OnImuSample() {
#include "main_imu.inc"
}

void OnBaroSample() {
#include "main_baro.inc"
}

void OnControlTimer() {
#include "main_control.inc"
}

// --- The memory of one rocket ----------------------------------------------------------

struct Settings {
  double tick_s;  // of the simulator
  double imu_hz;
  double baro_hz;
  float pid[3];  // kp, ki, kd
};

// The simulator's side of it.
thread_local struct Link {
  int64_t ticks = 0;       // of the simulator, since the flight computer was switched on
  float ground_m = 0.0f;   // what the simulator calls the altitude of the pad
  float gyro_rps[3] = {};  // at the last tick
  float accel_mps2[3] = {};
} link_;

void SwitchOn(const Settings& settings) {
  std::fill(std::begin(log_.entered), std::end(log_.entered), -1.0f);
  log_.released = -1.0f;
  g_filter = ctrl::MahonyFilter();
  EachController([&](auto& c) {
    using Controller = std::remove_reference_t<decltype(c)>;
    c = Controller();
    if constexpr (std::is_same_v<Controller, ctrl::PidController>) {
      for (int axis = 0; axis < 2; ++axis)
        c.SetGains(axis, settings.pid[0], settings.pid[1], settings.pid[2]);
    }
  });
  g_fsm = flight::FlightStateMachine();
  g_fsm.SetTransitionCallback(
      [](FlightState from, FlightState to, void* context) {
        log_.entered[static_cast<int>(to)] = log_.now;
        OnTransition(from, to, context);
      },
      nullptr);
  g_launch = flight::LaunchDetector();
  g_burnout = flight::BurnoutDetector();
  g_apogee = flight::ApogeeDetector();
  g_landed = flight::LandedDetector();
  g_gimbal = GimbalServos();
  g_state = decltype(g_state){};
  g_state.imu_ok = g_state.baro_ok = true;
  link_ = Link();
}

template <typename T, typename Visit>
void EachByte(const char* name, T& object, Visit visit) {
  unsigned char bytes[sizeof(T)];
  std::memcpy(bytes, &object, sizeof(T));
  for (unsigned char& byte : bytes)
    visit(name, byte);
  std::memcpy(&object, bytes, sizeof(T));
}

template <typename Controller, typename Visit>
void EachControllerVariable(Controller& c, Visit visit) {
  if constexpr (std::is_same_v<Controller, ctrl::PidController>) {
    for (ctrl::Pid* pid : {&c.pid_x_, &c.pid_y_}) {
      visit("pid_integral", pid->integral_);
      visit("pid_previous", pid->prev_measurement_);
      visit("pid_running", pid->has_prev_);
    }
  } else {
    EachByte("policy", c.memory_, visit);
  }
}

// Calls visit(name, variable) for everything that persists between two ticks.
//
// What the attitude loop runs through is visited as the numbers it is, so that control.analysis can
// linearise the loop around them. Of an exported policy, which has everything in one struct, and
// of g_state, to which main.cpp may add something any day, these are the bytes.
template <typename Visit>
void EachVariable(Visit visit) {
  const auto each = [&](const char* name, auto& array) {
    for (auto& element : array)
      visit(name, element);
  };
  visit("ticks", link_.ticks);
  visit("ground", link_.ground_m);
  each("gyro", link_.gyro_rps);
  each("accel", link_.accel_mps2);
  each("entered", log_.entered);
  visit("released", log_.released);
  each("quat", g_filter.q_);
  each("filter_integral", g_filter.integral_);
  EachController([&](auto& c) { EachControllerVariable(c, visit); });
  visit("slew", g_gimbal.slew_x_.current_);
  visit("slew", g_gimbal.slew_y_.current_);
  visit("state", g_fsm.state_);
  visit("time_in_state", g_fsm.time_in_state_);
  EachByte("g_state", g_state, visit);
  visit("altitude", g_state.alt_m);
  visit("climb", g_state.vz_mps);
  visit("baro_altitude", s_prev_alt);
  visit("baro_time", s_last_baro_us);
  visit("launch_time", g_launch.above_s_);
  visit("launch_detected", g_launch.detected_);
  visit("burnout_time", g_burnout.below_s_);
  visit("burnout_detected", g_burnout.detected_);
  visit("apogee_altitude", g_apogee.max_alt_m_);
  visit("apogee_count", g_apogee.below_count_);
  visit("apogee_detected", g_apogee.detected_);
  visit("landed_open", g_landed.window_open_);
  visit("landed_range", g_landed.alt_min_m_);
  visit("landed_range", g_landed.alt_max_m_);
  visit("landed_time", g_landed.quiet_s_);
  visit("landed_detected", g_landed.detected_);
}

void Load(const double* memory) {
  EachVariable([&](const char*, auto& variable) {
    using T = std::remove_reference_t<decltype(variable)>;
    if constexpr (std::is_floating_point_v<T>)
      variable = static_cast<T>(*memory++);
    else
      variable = static_cast<T>(std::llround(*memory++));
  });
}

// Returns the end of what it has written.
double* Save(double* memory) {
  EachVariable([&](const char*, auto& variable) { *memory++ = static_cast<double>(variable); });
  return memory;
}

// --- A tick of the simulator --------------------------------------------------------------

// What the simulator knows at a tick: the time and a ctrl::CtrlInput.
struct Seen {
  float time_s;
  ctrl::CtrlInput input;
};
constexpr int kSeen = 13;  // floats in it

// How many periods of a clock are over at the end of tick `k`, for `per_tick` of them in a tick.
int64_t Passed(int64_t k, double per_tick) {
  return static_cast<int64_t>(std::floor(static_cast<double>(k) * per_tick + 1e-6));
}

// The simulator takes a sample of its barometer at the first tick after a full period.
bool HasBaroSample(const Settings& settings, int64_t tick) {
  const double per_tick = settings.baro_hz * settings.tick_s;
  return Passed(tick + 1, per_tick) > Passed(tick, per_tick);
}

// Everything the vehicle does before the ignition command: the filter has settled, the pressure on
// the ground is known, and the ARM command has been given. A simulation that begins in mid-flight
// finds the launch detected already.
void Arm(const Settings& settings, const Seen& now) {
  const bool flies = now.time_s > 0.0f;
  g_filter.SetQuat(now.input.quat);
  link_.ground_m = flies ? 0.0f : now.input.alt_m;
  g_state.alt_m = s_prev_alt = now.input.alt_m - link_.ground_m;
  g_state.vz_mps = flies ? now.input.vz_mps : 0.0f;
  int64_t next = 0;
  while (!HasBaroSample(settings, next))
    ++next;
  const double since_last_s = 1.0 / settings.baro_hz - static_cast<double>(next) * settings.tick_s;
  s_last_baro_us = micros() - static_cast<uint32_t>(std::llround(1e6 * since_last_s));
  g_fsm.ExternalArm();
  if (flies) {
    flight::FsmInput in{};
    in.launch_detected = true;
    g_fsm.Update(in, 0.0f);
  }
}

// Runs from the previous tick to this one. In between, the IMU reads on the straight line from its
// last sample to the present one.
void Advance(const Settings& settings, const Seen& now) {
  const double before = static_cast<double>(link_.ticks - 1);
  const double imu = settings.imu_hz * settings.tick_s;
  const double control = 1e6 / kControlPeriodUs * settings.tick_s;

  int64_t sample = Passed(link_.ticks - 1, imu);
  const auto read_imu_until = [&](double share) {  // of this tick that has passed
    for (; static_cast<double>(sample + 1) <= (before + share) * imu + 1e-6; ++sample) {
      const auto at = static_cast<float>(static_cast<double>(sample + 1) / imu - before);
      for (int i = 0; i < 3; ++i) {
        const float gyro = link_.gyro_rps[i], accel = link_.accel_mps2[i];
        next_.gyro_rps[i] = gyro + at * (now.input.gyro_rps[i] - gyro);
        next_.accel_mps2[i] = accel + at * (now.input.accel_mps2[i] - accel);
      }
      const double period_us = 1e6 / settings.imu_hz;  // of which the timer counts whole ones
      next_.imu_dt_us =
          static_cast<uint32_t>(Passed(sample + 1, period_us) - Passed(sample, period_us));
      OnImuSample();
    }
  };
  const auto control_at = [&](float now_s) {
    log_.now = now_s;
    s_control_timer = kControlPeriodUs;
    OnControlTimer();
  };

  const int64_t first = Passed(link_.ticks - 1, control), last = Passed(link_.ticks, control);
  for (int64_t step = first + 1; step < last; ++step) {
    const double share = static_cast<double>(step) / control - before;
    read_imu_until(share);
    control_at(now.time_s - static_cast<float>((1.0 - share) * settings.tick_s));
  }
  read_imu_until(1.0);
  if (HasBaroSample(settings, link_.ticks)) {
    // Back to what the simulator's own filters have made the altitude from: see estimation/pad.py.
    const double height = static_cast<double>(now.input.alt_m - link_.ground_m);
    const double pressure = std::pow(1.0 - height / 44330.0, 1.0 / 0.1902949);
    next_.pressure_pa = static_cast<float>(pressure * g_state.ground_pressure_pa);
    log_.now = now.time_s;
    OnBaroSample();
  }
  if (last > first)
    control_at(now.time_s);
}

}  // namespace

extern "C" {

// Names of the numbers in the memory of one rocket, in their order, separated by blanks.
const char* flight_computer_layout() {
  static const std::string layout = [] {
    std::string names;
    EachVariable([&](const char* name, auto&) { names.append(name).append(" "); });
    return names;
  }();
  return layout.c_str();
}

// Advances `rows` flight computers by one tick of the simulator. Each has a row of `in`, which holds
// what is Seen and then its memory. A memory of zeros is one that has not been switched on yet. Its
// row of `out` gets where the firmware sends the nozzle, x and y in degrees, and the new memory.
void flight_computer_tick(int rows, const Settings* settings, const double* in, double* out) {
  static_assert(sizeof(Seen) == kSeen * sizeof(float));
  for (int row = 0; row < rows; ++row) {
    float fields[kSeen];
    std::copy_n(in, kSeen, fields);
    Seen seen;
    std::memcpy(&seen, fields, sizeof seen);
    const double* const memory = in + kSeen;

    SwitchOn(*settings);
    if (memory[0] > 0.5) {
      Load(memory);
      Advance(*settings, seen);
    } else {
      log_.now = seen.time_s;
      Arm(*settings, seen);
    }
    ++link_.ticks;
    std::copy_n(seen.input.gyro_rps, 3, link_.gyro_rps);
    std::copy_n(seen.input.accel_mps2, 3, link_.accel_mps2);
    out[0] = g_gimbal.slew_x_.current();
    out[1] = g_gimbal.slew_y_.current();
    double* const end = Save(out + 2);
    in = memory + (end - out - 2);
    out = end;
  }
}

}  // extern "C"
