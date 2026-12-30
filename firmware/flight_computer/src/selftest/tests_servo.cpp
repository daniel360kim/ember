#include <PWMServo.h>

#include "actuators/gimbal_math.h"
#include "pins.h"
#include "tests.h"

namespace selftest {

namespace {

// Sweeps one gimbal axis over the travel the flight firmware can command
// (±kMaxGimbalDeg through the same calibration mapping), so the test cannot
// push a connected linkage past its limits.
TestResult SweepGimbalServo(const char* label, uint8_t pin) {
  char what[40];
  snprintf(what, sizeof(what), "gimbal servo on %s", label);
  if (!PromptAttached(what)) {
    return Skip("not attached");
  }
  const float v6_before = ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE);
  if (v6_before < 5.5f) {
    return Fail("6V rail %.2f V — battery connected?", v6_before);
  }
  const actuators::AxisCal cal{};
  const int center = lroundf(actuators::GimbalToServoDeg(0.0f, cal));
  const int end_a = lroundf(actuators::GimbalToServoDeg(-actuators::kMaxGimbalDeg, cal));
  const int end_b = lroundf(actuators::GimbalToServoDeg(actuators::kMaxGimbalDeg, cal));
  PWMServo servo;
  servo.attach(pin);
  servo.write(center);
  delay(500);
  Serial.printf("Sweeping %s %d -> %d -> %d -> %d deg...\n", label, center, end_a, end_b, center);
  float v6_min = v6_before;
  int deg = center;
  for (const int target : {end_a, end_b, center}) {
    while (deg != target) {
      deg += target > deg ? 1 : -1;
      servo.write(deg);
      delay(15);
      v6_min = min(v6_min, ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE));
    }
  }
  // PWMServo on Teensy 4.x has no detach(); it stays parked at center.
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
  return SweepGimbalServo("J6 (X axis)", pins::GIMBAL_SERVO_X);
}
TestResult TestServo2() {
  return SweepGimbalServo("J7 (Y axis)", pins::GIMBAL_SERVO_Y);
}

// Parachute deployment servo on J9 TX — the replacement for the pyro channels
// (see .claude/docs/hardware-defects.md HW-003). Unlike SweepGimbalServo this
// exercises the two angles that actually matter, and leaves the mechanism
// STOWED on every exit path so the test can't hand back a released chute.
TestResult TestDeployServo() {
  if (!PromptAttached("parachute deployment servo on J9 TX")) {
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
