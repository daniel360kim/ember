// Rail voltage monitoring via the ADC dividers.

#pragma once

#include <Arduino.h>

#include "pins.h"

namespace status {

struct Rails {
  float vbatt, v6, v5, v3;
};

class Power {
public:
  void Begin() {
    analogReadResolution(12);
    analogReadAveraging(16);
  }

  Rails Read() const {
    return Rails{ReadRail(pins::VDIV_BATT, pins::DIV_BATT_SCALE),
                 ReadRail(pins::VDIV_6V, pins::DIV_HALF_SCALE),
                 ReadRail(pins::VDIV_5V, pins::DIV_HALF_SCALE),
                 ReadRail(pins::VDIV_3V3, pins::DIV_HALF_SCALE)};
  }

  // 2S LiPo low threshold; below this the low-batt flag is raised.
  static constexpr float kLowBattV = 6.6f;

  static bool OnBattery(const Rails& r) {
    return r.vbatt > 5.0f;
  }

private:
  static float ReadRail(uint8_t pin, float scale) {
    return analogRead(pin) * (3.3f / 4095.0f) * scale;
  }
};

}  // namespace status
