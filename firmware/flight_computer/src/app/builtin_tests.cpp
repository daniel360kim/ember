#include "builtin_tests.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace app {

namespace {
constexpr const char* kNames[kTestCount] = {
    "baro read",
    "imu read",
    "sd card",
    "radio init",
    "rails",
    "baro interrupt",
    "imu interrupt",
    "sd bench",
    "gimbal sweep",
    "buzzer",
    "led cycle",
};
constexpr uint8_t kPass = 0, kFail = 1, kRunning = 3;
constexpr uint32_t kBenchTotal = 256u * 1024u;
constexpr uint32_t kBenchChunk = 8192;
uint8_t g_bench_buf[kBenchChunk];
}  // namespace

const char* TestName(uint8_t id) {
  return id < kTestCount ? kNames[id] : "?";
}

void BuiltinTests::SendResult(uint8_t id, uint8_t verdict, const char* detail) {
  if (reply_ == nullptr)
    return;
  proto::TestResult r{};
  r.test_id = id;
  r.verdict = verdict;
  strncpy(r.detail, detail, sizeof(r.detail) - 1);
  reply_->Send(proto::MsgType::kTestResult, r);
}

void BuiltinTests::Finish(uint8_t verdict, const char* detail) {
  SendResult(active_, verdict, detail);
  active_ = -1;
  reply_ = nullptr;
}

proto::AckStatus BuiltinTests::Start(uint8_t id, comms::Transport& t) {
  if (id >= kTestCount)
    return proto::AckStatus::kBadParam;
  if (busy())
    return proto::AckStatus::kBusy;

  reply_ = &t;
  char d[24];

  switch (id) {
    // -- Instant tests --------------------------------------------------
    case kTestBaroRead: {
      active_ = id;
      drivers::BaroSample s{};
      const bool ok =
          *d_.baro_ok && d_.baro->ReadSample(&s) && s.pressure_pa > 60000 && s.pressure_pa < 108000;
      snprintf(
          d, sizeof(d), "%.1fkPa %.1fC", (double)s.pressure_pa / 1000.0, (double)s.temperature_c);
      Finish(ok ? kPass : kFail, ok ? d : "out of range / dead");
      return proto::AckStatus::kOk;
    }
    case kTestImuRead: {
      active_ = id;
      const bool ok = *d_.imu_ok && fabsf(*d_.accel_mag - 9.81f) < 1.5f && *d_.gyro_mag < 0.3f;
      snprintf(d, sizeof(d), "|a|=%.2f |g|=%.2f", (double)*d_.accel_mag, (double)*d_.gyro_mag);
      Finish(ok ? kPass : kFail, d);
      return proto::AckStatus::kOk;
    }
    case kTestSdCard:
      active_ = id;
      Finish(d_.logger->card_ok() ? kPass : kFail,
             d_.logger->card_ok() ? "card mounted" : "no card");
      return proto::AckStatus::kOk;
    case kTestRadio:
      active_ = id;
      Finish(*d_.radio_ok ? kPass : kFail, *d_.radio_ok ? "nrf24 up" : "nrf24 down");
      return proto::AckStatus::kOk;
    case kTestRails: {
      active_ = id;
      const status::Rails r = d_.power->Read();
      // 3V3/5V must always be present; 6V/batt only on battery power.
      const bool core_ok = r.v3 > 3.0f && r.v3 < 3.6f && r.v5 > 4.5f && r.v5 < 5.5f;
      snprintf(d,
               sizeof(d),
               "%.1f/%.1f/%.1f/%.1fV",
               (double)r.vbatt,
               (double)r.v6,
               (double)r.v5,
               (double)r.v3);
      Finish(core_ok ? kPass : kFail, d);
      return proto::AckStatus::kOk;
    }

    // -- Phased tests ----------------------------------------------------
    case kTestBaroInt:
    case kTestImuInt:
      active_ = id;
      int_seen_ = false;
      phase_start_ms_ = millis();
      SendResult(id, kRunning, "watching INT pin");
      return proto::AckStatus::kOk;

    case kTestSdBench: {
      if (!d_.logger->card_ok() || d_.logger->logging()) {
        active_ = id;
        Finish(kFail, d_.logger->logging() ? "busy logging" : "no card");
        return proto::AckStatus::kOk;
      }
      if (!bench_file_.open("gs_bench.bin", O_RDWR | O_CREAT | O_TRUNC)) {
        active_ = id;
        Finish(kFail, "open failed");
        return proto::AckStatus::kOk;
      }
      active_ = id;
      bench_bytes_ = 0;
      bench_start_us_ = micros();
      memset(g_bench_buf, 0xA5, sizeof(g_bench_buf));
      SendResult(id, kRunning, "writing 256 KB");
      return proto::AckStatus::kOk;
    }

    case kTestGimbalSweep:
      active_ = id;
      phase_ = 0;
      phase_start_ms_ = last_step_ms_ = millis();
      SendResult(id, kRunning, "sweeping X then Y");
      return proto::AckStatus::kOk;

    case kTestBuzzer:
      active_ = id;
      phase_ = 0;
      phase_start_ms_ = millis();
      SendResult(id, kRunning, "3 chirps");
      return proto::AckStatus::kOk;

    case kTestLedCycle:
      active_ = id;
      phase_ = 0;
      phase_start_ms_ = millis();
      SendResult(id, kRunning, "R G B W");
      return proto::AckStatus::kOk;
  }
  return proto::AckStatus::kBadParam;
}

void BuiltinTests::StopGimbalSweep(const char* why) {
  if (gimbal_sweeping())
    Finish(kFail, why);
}

void BuiltinTests::Service() {
  if (!busy())
    return;
  const uint32_t now = millis();
  const uint32_t in_phase = now - phase_start_ms_;

  switch (active_) {
    case kTestBaroInt:
      if (digitalReadFast(pins::INT_BARO))
        int_seen_ = true;
      if (int_seen_)
        Finish(kPass, "INT_BARO pulsing");
      else if (in_phase > 300)
        Finish(kFail, "no INT edge in 300ms");
      break;

    case kTestImuInt:
      if (digitalReadFast(pins::INT_IMU_1))
        int_seen_ = true;
      if (int_seen_)
        Finish(kPass, "INT1 (gyro drdy) ok");
      else if (in_phase > 300)
        Finish(kFail, "no INT1 edge in 300ms");
      break;

    case kTestSdBench: {
      // One chunk per Service() call keeps the loop responsive.
      bench_file_.write(g_bench_buf, kBenchChunk);
      bench_bytes_ += kBenchChunk;
      if (bench_bytes_ >= kBenchTotal) {
        bench_file_.sync();
        const float secs = (micros() - bench_start_us_) * 1e-6f;
        const float mbs = (bench_bytes_ / 1048576.0f) / secs;
        bench_file_.close();
        d_.logger->fs().remove("gs_bench.bin");
        char d[24];
        snprintf(d, sizeof(d), "%.2f MB/s", (double)mbs);
        Finish(mbs >= 1.0f ? kPass : kFail, d);
      }
      break;
    }

    case kTestGimbalSweep: {
      // 0-2 s: X sweeps 0 -> +limit -> -limit -> 0, then the same on Y, both
      // slew-limited. A polar mount first needs the time to turn its plane from
      // X to Y, which it does for a small deflection to that side.
      if (now == last_step_ms_)
        break;
      const float dt = min(now - last_step_ms_, 5u) * 1e-3f;
      last_step_ms_ = now;
      const actuators::Mount& mount = d_.gimbal->mount();
      const float turn_s = mount.kind == actuators::kMountPolar ? 90.0f / mount.turn_dps : 0.0f;
      const float t = in_phase * 1e-3f;
      const bool x_axis = t < 2.0f;
      const float u = x_axis ? t : t - 2.0f - turn_s;
      float share = 0.0f;  // of the limit
      if (u < 0.0f)
        share = 0.5f / mount.limit_deg;
      else if (u < 0.5f)
        share = u * 2.0f;  // -> +1
      else if (u < 1.5f)
        share = 1.0f - (u - 0.5f) * 2.0f;  // -> -1
      else
        share = -1.0f + (u - 1.5f) * 2.0f;  // -> 0
      const float target = share * mount.limit_deg;
      d_.gimbal->SetDeflection(x_axis ? target : 0.0f, x_axis ? 0.0f : target, dt);
      if (!x_axis && u >= 2.0f) {
        d_.gimbal->Center();
        Finish(kPass, "sweep complete (verify!)");
      }
      break;
    }

    case kTestBuzzer: {
      // BZ1 is a passive transducer — a DC level is inaudible; drive with
      // tone() near resonance (see status/indicators.h).
      const uint32_t cycle = in_phase / 200;  // 100ms on / 100ms off
      if ((in_phase % 200) < 100)
        tone(pins::BUZZER, 4000);
      else
        noTone(pins::BUZZER);
      if (cycle >= 3) {
        noTone(pins::BUZZER);
        Finish(kPass, "chirped (audible?)");
      }
      break;
    }

    case kTestLedCycle: {
      const uint32_t step = in_phase / 300;
      analogWrite(pins::LED_R, (step == 0 || step == 3) ? 255 : 0);
      analogWrite(pins::LED_G, (step == 1 || step == 3) ? 255 : 0);
      analogWrite(pins::LED_B, (step == 2 || step == 3) ? 255 : 0);
      if (step >= 4) {
        analogWrite(pins::LED_R, 0);
        analogWrite(pins::LED_G, 0);
        analogWrite(pins::LED_B, 0);
        Finish(kPass, "R G B W shown");
      }
      break;
    }

    default:
      break;
  }
}

}  // namespace app
