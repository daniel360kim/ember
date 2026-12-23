// Flight event detectors: launch, burnout, apogee, landing.
//
// Each detector is a small state machine fed one sample at a time; time comes
// in through the dt (or per-sample) arguments — no clock calls, so the same
// code runs in the flight loop and in native unit tests. All detectors latch
// once triggered until Reset().
//
// Pure C++17 — no Arduino.h (compiled by the native test env).

#pragma once

namespace flight {

// Launch: |accel| above threshold sustained for the hold time. Feed the raw
// accelerometer magnitude (specific force) — on the pad it reads ~9.81 m/s².
//
// The threshold must be within reach of the heaviest rocket the motor can lift:
// specific force is thrust over mass, so an F15 (25 N peak) under 1.1 kg never
// gets past 23 m/s². This is the only way out of ARMED, and a miss means no TVC
// and no parachute, so it errs on the sensitive side: at 15 m/s² such a rocket
// stays above the threshold for 0.29 s even with a motor 10 % weak. A false
// trigger takes a jerk of 0.5 m/s within the hold time.
class LaunchDetector {
public:
  struct Config {
    static constexpr float kDefaultAccelThresholdMps2 = 15.0f;
    static constexpr float kDefaultHoldS = 0.100f;

    float accel_threshold_mps2 = kDefaultAccelThresholdMps2;
    float hold_s = kDefaultHoldS;
  };

  LaunchDetector() = default;
  explicit LaunchDetector(const Config& cfg) : cfg_(cfg) {}

  // Returns true once launch has been detected (latched).
  bool Update(float accel_mag_mps2, float dt);
  bool detected() const {
    return detected_;
  }
  void Reset();

private:
  Config cfg_{};
  float above_s_ = 0.0f;
  bool detected_ = false;
};

// Burnout: body-z (axial) specific force below threshold — thrust gone, drag
// pulling negative — sustained for the hold time. Only meaningful during
// BOOST; the caller gates when it feeds this.
class BurnoutDetector {
public:
  struct Config {
    static constexpr float kDefaultAxialThresholdMps2 = 0.0f;
    static constexpr float kDefaultHoldS = 0.150f;

    float axial_threshold_mps2 = kDefaultAxialThresholdMps2;
    float hold_s = kDefaultHoldS;
  };

  BurnoutDetector() = default;
  explicit BurnoutDetector(const Config& cfg) : cfg_(cfg) {}

  // Returns true once burnout has been detected (latched).
  bool Update(float axial_accel_mps2, float dt);
  bool detected() const {
    return detected_;
  }
  void Reset();

private:
  Config cfg_{};
  float below_s_ = 0.0f;
  bool detected_ = false;
};

// Apogee: baro vertical velocity below threshold for N consecutive samples,
// OR altitude fallen more than alt_drop_m below the tracked maximum (fallback
// for a noisy/failed velocity estimate). Feed once per baro sample (~50 Hz).
class ApogeeDetector {
public:
  struct Config {
    static constexpr float kDefaultVzThresholdMps = -1.0f;
    static constexpr int kDefaultVzSamples = 5;  // 5 samples @ 50 Hz = 100 ms
    static constexpr float kDefaultAltDropM = 3.0f;

    float vz_threshold_mps = kDefaultVzThresholdMps;
    int vz_samples = kDefaultVzSamples;
    float alt_drop_m = kDefaultAltDropM;
  };

  ApogeeDetector() = default;
  explicit ApogeeDetector(const Config& cfg) : cfg_(cfg) {}

  // Returns true once apogee has been detected (latched).
  bool Update(float alt_m, float vz_mps);
  bool detected() const {
    return detected_;
  }
  float max_alt_m() const {
    return max_alt_m_;
  }
  void Reset();

private:
  Config cfg_{};
  float max_alt_m_ = -1e9f;
  int below_count_ = 0;
  bool detected_ = false;
};

// Landed: altitude stays inside a small band AND the gyro is quiet for a full
// window. Any excursion (altitude out of band, gyro above threshold) restarts
// the window. Only meaningful during DESCENT; the caller gates the feed.
class LandedDetector {
public:
  struct Config {
    static constexpr float kDefaultAltBandM = 2.0f;
    static constexpr float kDefaultWindowS = 5.0f;
    static constexpr float kDefaultGyroQuietRps = 0.2f;  // ~11 deg/s

    float alt_band_m = kDefaultAltBandM;
    float window_s = kDefaultWindowS;
    float gyro_quiet_rps = kDefaultGyroQuietRps;
  };

  LandedDetector() = default;
  explicit LandedDetector(const Config& cfg) : cfg_(cfg) {}

  // Returns true once landing has been detected (latched).
  bool Update(float alt_m, float gyro_mag_rps, float dt);
  bool detected() const {
    return detected_;
  }
  void Reset();

private:
  Config cfg_{};
  bool window_open_ = false;
  float alt_min_m_ = 0.0f;
  float alt_max_m_ = 0.0f;
  float quiet_s_ = 0.0f;
  bool detected_ = false;
};

}  // namespace flight
