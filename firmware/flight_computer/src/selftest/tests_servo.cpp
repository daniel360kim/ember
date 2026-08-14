#include <PWMServo.h>

#include "pins.h"
#include "tests.h"

namespace selftest {

namespace {

TestResult SweepServo(const char* label, uint8_t pin) {
  char what[32];
  snprintf(what, sizeof(what), "servo on %s", label);
  if (!PromptAttached(what)) {
    return Skip("not attached");
  }
  const float v6_before = ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE);
  if (v6_before < 5.5f) {
    return Fail("6V rail %.2f V — battery connected?", v6_before);
  }
  PWMServo servo;
  servo.attach(pin);
  Serial.printf("Sweeping %s 20 -> 160 -> 20 deg...\n", label);
  float v6_min = v6_before;
  for (int pass = 0; pass < 2; ++pass) {
    for (int deg = 20; deg <= 160; deg += 5) {
      servo.write(pass == 0 ? deg : 180 - deg);
      delay(30);
      v6_min = min(v6_min, ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE));
    }
  }
  // PWMServo on Teensy 4.x has no detach(); park at center instead.
  servo.write(90);
  delay(300);
  const bool ok = PromptYesNo("Did the servo sweep smoothly?");
  if (!ok) {
    return Fail("motion not confirmed (6V min %.2f V during sweep)", v6_min);
  }
  if (v6_min < 5.5f) {
    return Fail("motion ok but 6V drooped to %.2f V under load", v6_min);
  }
  return Pass("sweep confirmed, 6V min %.2f V", v6_min);
}

}  // namespace

TestResult TestServo1() {
  return SweepServo("SERVO_1 (J6)", pins::SERVO_1);
}
TestResult TestServo2() {
  return SweepServo("SERVO_2 (J7)", pins::SERVO_2);
}

// Parachute deployment servo on J6 — the replacement for the pyro channels
// (see .claude/docs/hardware-defects.md HW-003). Unlike SweepServo this
// exercises the two angles that actually matter, and leaves the mechanism
// STOWED on every exit path so the test can't hand back a released chute.
TestResult TestDeployServo() {
  if (!PromptAttached("parachute deployment servo on J6")) {
    return Skip("not attached");
  }
  const float v6_before = ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE);
  if (v6_before < 5.5f) {
    // The servo rail is the +6V buck, which is battery-only.
    return Fail("6V rail %.2f V — battery connected?", v6_before);
  }

  PWMServo servo;
  servo.attach(pins::DEPLOY_SERVO);
  Serial.printf("Stowing (%d deg)...\n", pins::DEPLOY_ANGLE_STOWED);
  servo.write(pins::DEPLOY_ANGLE_STOWED);
  delay(700);
  if (!PromptYesNo("Mechanism STOWED and holding the chute captive?")) {
    // Nothing to restore — already commanded stowed.
    return Fail("stowed position not confirmed — recalibrate DEPLOY_ANGLE_STOWED");
  }

  Serial.printf("Releasing (%d deg)...\n", pins::DEPLOY_ANGLE_RELEASED);
  servo.write(pins::DEPLOY_ANGLE_RELEASED);
  float v6_min = v6_before;
  for (int i = 0; i < 20; ++i) {
    delay(35);
    v6_min = min(v6_min, ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE));
  }
  const bool released = PromptYesNo("Mechanism RELEASED fully?");

  // Re-stow before reporting, whatever the operator answered.
  servo.write(pins::DEPLOY_ANGLE_STOWED);
  delay(700);
  Serial.println("re-stowed");

  if (!released) {
    return Fail("release not confirmed (6V min %.2f V) — recalibrate DEPLOY_ANGLE_RELEASED",
                v6_min);
  }
  if (v6_min < 5.5f) {
    return Fail("released but 6V drooped to %.2f V under load", v6_min);
  }
  return Pass("stow -> release -> stow confirmed, 6V min %.2f V", v6_min);
}

}  // namespace selftest
