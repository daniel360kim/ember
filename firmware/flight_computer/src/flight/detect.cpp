#include "detect.h"

#include <algorithm>

namespace flight {

bool LaunchDetector::Update(float accel_mag_mps2, float dt) {
  if (detected_)
    return true;
  if (accel_mag_mps2 > cfg_.accel_threshold_mps2) {
    above_s_ += dt;
    if (above_s_ >= cfg_.hold_s)
      detected_ = true;
  } else {
    above_s_ = 0.0f;
  }
  return detected_;
}

void LaunchDetector::Reset() {
  above_s_ = 0.0f;
  detected_ = false;
}

bool BurnoutDetector::Update(float axial_accel_mps2, float dt) {
  if (detected_)
    return true;
  if (axial_accel_mps2 < cfg_.axial_threshold_mps2) {
    below_s_ += dt;
    if (below_s_ >= cfg_.hold_s)
      detected_ = true;
  } else {
    below_s_ = 0.0f;
  }
  return detected_;
}

void BurnoutDetector::Reset() {
  below_s_ = 0.0f;
  detected_ = false;
}

bool ApogeeDetector::Update(float alt_m, float vz_mps) {
  max_alt_m_ = std::max(max_alt_m_, alt_m);
  if (detected_)
    return true;

  if (vz_mps < cfg_.vz_threshold_mps) {
    if (++below_count_ >= cfg_.vz_samples)
      detected_ = true;
  } else {
    below_count_ = 0;
  }
  if (alt_m < max_alt_m_ - cfg_.alt_drop_m)
    detected_ = true;
  return detected_;
}

void ApogeeDetector::Reset() {
  max_alt_m_ = -1e9f;
  below_count_ = 0;
  detected_ = false;
}

bool LandedDetector::Update(float alt_m, float gyro_mag_rps, float dt) {
  if (detected_)
    return true;

  if (!window_open_) {
    window_open_ = true;
    alt_min_m_ = alt_max_m_ = alt_m;
    quiet_s_ = 0.0f;
  }
  alt_min_m_ = std::min(alt_min_m_, alt_m);
  alt_max_m_ = std::max(alt_max_m_, alt_m);

  if (gyro_mag_rps > cfg_.gyro_quiet_rps || (alt_max_m_ - alt_min_m_) > cfg_.alt_band_m) {
    // Excursion — restart the window anchored at the current altitude.
    alt_min_m_ = alt_max_m_ = alt_m;
    quiet_s_ = 0.0f;
    return false;
  }

  quiet_s_ += dt;
  if (quiet_s_ >= cfg_.window_s)
    detected_ = true;
  return detected_;
}

void LandedDetector::Reset() {
  window_open_ = false;
  alt_min_m_ = alt_max_m_ = 0.0f;
  quiet_s_ = 0.0f;
  detected_ = false;
}

}  // namespace flight
