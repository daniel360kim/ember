// RGB LED + buzzer status patterns per flight state. Non-blocking: call
// Update() from the loop.

#pragma once

#include <Arduino.h>

#include "pins.h"
#include "protocol.h"

namespace status {

class Indicators {
public:
  void Begin() {
    for (uint8_t p : {pins::LED_R, pins::LED_G, pins::LED_B, pins::LED_SIGNAL, pins::BUZZER}) {
      pinMode(p, OUTPUT);
      digitalWriteFast(p, LOW);
    }
  }

  // Blocking (~0.5 s); call once from setup(). Rising arpeggio with the LED
  // stepping green -> white in sync with the notes.
  void PlayBootMelody() {
    struct Note {
      uint16_t hz;
      uint8_t r, g, b;
    };
    static constexpr Note kMelody[] = {
        {1568, 0, 60, 0},       // G6
        {2093, 0, 140, 20},     // C7
        {2637, 40, 220, 60},    // E7
        {3136, 255, 255, 255},  // G7
    };
    for (const auto& n : kMelody) {
      Rgb(n.r, n.g, n.b);
      tone(pins::BUZZER, n.hz);
      delay(120);
    }
    noTone(pins::BUZZER);
    Rgb(0, 0, 0);
  }

  void Update(proto::FlightState state, bool sd_ok, uint32_t now_ms) {
    // Colors: IDLE breathing green; ARMED solid red + slow beep; BOOST/COAST
    // solid white; DESCENT blue blink; LANDED green blink + chirp (locator);
    // ERROR fast red blink + fast beep. SD fault turns the signal LED on.
    digitalWriteFast(pins::LED_SIGNAL, sd_ok ? LOW : HIGH);
    const uint32_t t = now_ms;
    switch (state) {
      case proto::FlightState::kIdle: {
        const float phase = (t % 3000) / 3000.0f;
        const float tri = phase < 0.5f ? phase * 2.0f : (1.0f - phase) * 2.0f;
        Rgb(0, static_cast<uint8_t>(40 + 160 * tri), 0);
        Buzzer(false);
        break;
      }
      case proto::FlightState::kArmed:
        Rgb(255, 0, 0);
        Buzzer((t % 2000) < 60);
        break;
      case proto::FlightState::kBoost:
      case proto::FlightState::kCoast:
      case proto::FlightState::kApogee:
        Rgb(255, 255, 255);
        Buzzer(false);
        break;
      case proto::FlightState::kDescent:
        Rgb(0, 0, (t % 500) < 250 ? 255 : 0);
        Buzzer(false);
        break;
      case proto::FlightState::kLanded:
        Rgb(0, (t % 1000) < 100 ? 255 : 0, 0);
        Buzzer((t % 3000) < 150);
        break;
      case proto::FlightState::kError:
      default:
        Rgb((t % 250) < 125 ? 255 : 0, 0, 0);
        Buzzer((t % 500) < 100);
        break;
    }
  }

private:
  static void Rgb(uint8_t r, uint8_t g, uint8_t b) {
    analogWrite(pins::LED_R, r);
    analogWrite(pins::LED_G, g);
    analogWrite(pins::LED_B, b);
  }
  // BZ1 is a passive transducer: a DC level only holds the diaphragm displaced
  // (inaudible click), so it must be driven with tone() at resonance.
  static void Buzzer(bool on) {
    static bool s_on = false;
    if (on == s_on)
      return;
    s_on = on;
    if (on)
      tone(pins::BUZZER, kBeepHz);
    else
      noTone(pins::BUZZER);
  }

  // Tune to the fitted part's resonant frequency (selftest sweep 1-4 kHz can
  // find it by ear).
  static constexpr uint16_t kBeepHz = 4000;
};

}  // namespace status
