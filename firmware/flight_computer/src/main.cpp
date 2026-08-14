#include <Arduino.h>

#include "pins.h"

// LED demo sketch — smooth rainbow cycle on the RGB status LED + a strobing
// flash on the signal LED. Not the sensor-streaming build; swap back with
// `git checkout -- src/main.cpp` when done recording.

namespace {

void hsvToRgb(float h, uint8_t& r, uint8_t& g, uint8_t& b) {
  h = fmodf(h, 360.0f);
  float c = 1.0f;  // full saturation/value
  float x = c * (1.0f - fabsf(fmodf(h / 60.0f, 2.0f) - 1.0f));
  float rf, gf, bf;
  if (h < 60) {
    rf = c; gf = x; bf = 0;
  } else if (h < 120) {
    rf = x; gf = c; bf = 0;
  } else if (h < 180) {
    rf = 0; gf = c; bf = x;
  } else if (h < 240) {
    rf = 0; gf = x; bf = c;
  } else if (h < 300) {
    rf = x; gf = 0; bf = c;
  } else {
    rf = c; gf = 0; bf = x;
  }
  r = static_cast<uint8_t>(rf * 255);
  g = static_cast<uint8_t>(gf * 255);
  b = static_cast<uint8_t>(bf * 255);
}

}  // namespace

void setup() {
  // SAFETY (.claude/docs/safety.md): pyro outputs to a known-safe state
  // before anything else, even in this LED-only demo build.
  digitalWrite(pins::FIRE_1, LOW);
  digitalWrite(pins::FIRE_2, LOW);
  pinMode(pins::FIRE_1, OUTPUT);
  pinMode(pins::FIRE_2, OUTPUT);
  digitalWrite(pins::ARM_1, LOW);
  digitalWrite(pins::ARM_2, LOW);
  pinMode(pins::ARM_1, OUTPUT);
  pinMode(pins::ARM_2, OUTPUT);

  pinMode(pins::LED_R, OUTPUT);
  pinMode(pins::LED_G, OUTPUT);
  pinMode(pins::LED_B, OUTPUT);
  pinMode(pins::LED_SIGNAL, OUTPUT);
}

void loop() {
  uint32_t t = millis();

  // Smooth rainbow cycle, ~6s per full loop.
  float hue = fmodf(t / 6000.0f * 360.0f, 360.0f);
  uint8_t r, g, b;
  hsvToRgb(hue, r, g, b);
  analogWrite(pins::LED_R, r);
  analogWrite(pins::LED_G, g);
  analogWrite(pins::LED_B, b);

  // Signal LED: fast triple-flash, then a pause, on repeat.
  static constexpr uint32_t kFlashOn = 80;
  static constexpr uint32_t kFlashOff = 120;
  static constexpr uint32_t kFlashesPerBurst = 3;
  static constexpr uint32_t kBurstPeriod = 2000;
  uint32_t phase = t % kBurstPeriod;
  uint32_t slot = kFlashOn + kFlashOff;
  bool on = (phase < kFlashesPerBurst * slot) && ((phase % slot) < kFlashOn);
  digitalWrite(pins::LED_SIGNAL, on ? HIGH : LOW);

  delay(10);
}
