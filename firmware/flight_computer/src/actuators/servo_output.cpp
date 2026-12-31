#include "servo_output.h"

#include <Arduino.h>

#include <cmath>

#include "servo_pulse.h"

namespace actuators {

void ServoOutput::Attach(uint8_t pin) {
  analogWriteFrequency(pin, kServoHz);
  digitalWrite(pin, LOW);
  pinMode(pin, OUTPUT);
  pin_ = pin;
}

void ServoOutput::Write(float deg) {
  if (pin_ == kNoPin || std::isnan(deg))
    return;
  angle_deg_ = Clamp(deg, low_deg_, high_deg_);
  // The resolution is one global of the core, and the status LED counts on its
  // usual 8 bits: put it back before anything else can call analogWrite().
  noInterrupts();
  const uint32_t previous = analogWriteResolution(kServoDutyBits);
  analogWrite(pin_, ServoDuty(angle_deg_));
  analogWriteResolution(previous);
  interrupts();
}

}  // namespace actuators
