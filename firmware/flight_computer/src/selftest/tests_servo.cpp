#include "actuators/calibration.h"
#include "actuators/calibration_store.h"
#include "actuators/gimbal_math.h"
#include "actuators/mount.h"
#include "actuators/servo_output.h"
#include "actuators/servos.h"
#include "pins.h"
#include "tests.h"

namespace selftest {

namespace {

// What the ground station has stored for a servo, or else the defaults, so that
// these tests drive the same angles as the flight firmware.
actuators::ServoCal SavedCal(uint8_t mount_kind, uint8_t servo) {
  actuators::ServoCal cal = actuators::DefaultCal(mount_kind, servo);
  const bool stored = actuators::LoadCal(actuators::CalSlot(mount_kind, servo), &cal);
  Serial.printf("Calibration: %s, limits %.1f..%.1f deg\n",
                stored ? "saved one" : "NONE SAVED, using the defaults",
                cal.low_deg(),
                cal.high_deg());
  return cal;
}

// Sweeps J6 or J7 over the travel that the flight firmware can command on the
// saved mount, through the same calibration and limits, so the test cannot push
// a connected linkage past them. That is the full deflection to both sides, but
// for J6 of a polar mount, which turns the plane, everything within its limits.
TestResult SweepNozzleServo(const char* label, uint8_t pin, uint8_t servo_id) {
  char what[40];
  snprintf(what, sizeof(what), "nozzle servo on %s", label);
  if (!PromptAttached(what)) {
    return Skip("not attached");
  }
  const float v6_before = ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE);
  if (v6_before < 5.5f) {
    return Fail("6V rail %.2f V — battery connected?", v6_before);
  }
  actuators::Mount mount = actuators::kDefaultMount;
  const bool stored = actuators::LoadMount(&mount);
  const bool polar = mount.kind == actuators::kMountPolar;
  Serial.printf("Mount: %s, %.1f deg, %s\n",
                polar ? "polar" : "XY",
                mount.limit_deg,
                stored ? "saved" : "NOT SAVED, the default");
  const actuators::ServoCal saved = SavedCal(mount.kind, servo_id);
  const actuators::AxisCal cal = actuators::ToAxisCal(saved);
  const float low = saved.low_deg(), high = saved.high_deg();
  const actuators::PlaneRange travel =
      polar && servo_id == actuators::kServoJ6
          ? actuators::RangeOfPlane(cal, low, high)
          : actuators::PlaneRange{-mount.limit_deg, mount.limit_deg};
  const auto servo_deg = [&](float mount_deg) {
    return actuators::Clamp(actuators::MountToServoDeg(mount_deg, cal), low, high);
  };
  const float center = servo_deg(0.0f);
  const float end_a = servo_deg(travel.lo);
  const float end_b = servo_deg(travel.hi);
  actuators::ServoOutput servo;
  servo.Attach(pin);
  servo.SetLimits(low, high);
  servo.Write(center);
  delay(500);
  Serial.printf(
      "Sweeping %s %.1f -> %.1f -> %.1f -> %.1f deg...\n", label, center, end_a, end_b, center);
  float v6_min = v6_before;
  float deg = center;
  for (const float target : {end_a, end_b, center}) {
    while (deg != target) {
      deg = fabsf(target - deg) <= 1.0f ? target : deg + (target > deg ? 1.0f : -1.0f);
      servo.Write(deg);
      delay(15);
      v6_min = min(v6_min, ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE));
    }
  }
  // The timer keeps the servo parked at center after this returns.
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
  return SweepNozzleServo("J6", pins::NOZZLE_SERVO_J6, actuators::kServoJ6);
}
TestResult TestServo2() {
  return SweepNozzleServo("J7", pins::NOZZLE_SERVO_J7, actuators::kServoJ7);
}

// Parachute deployment servo on J9 TX — the replacement for the pyro channels
// (see .claude/docs/hardware-defects.md HW-003). Unlike SweepNozzleServo this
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

  // The parachute servo has the same calibration with every mount.
  const actuators::ServoCal cal = SavedCal(actuators::kMountXy, actuators::kServoDeploy);
  const float stowed_deg = cal.a, released_deg = cal.b;
  actuators::ServoOutput servo;
  servo.Attach(pins::DEPLOY_SERVO);
  servo.SetLimits(cal.low_deg(), cal.high_deg());
  Serial.printf("Stowing (%.1f deg)...\n", stowed_deg);
  servo.Write(stowed_deg);
  delay(700);
  if (!PromptYesNo("Mechanism STOWED and holding the chute captive?")) {
    // Nothing to restore — already commanded stowed.
    return Fail("stowed position not confirmed — recalibrate it from the ground station");
  }

  Serial.printf("Releasing (%.1f deg)...\n", released_deg);
  servo.Write(released_deg);
  float v6_min = v6_before;
  for (int i = 0; i < 20; ++i) {
    delay(35);
    v6_min = min(v6_min, ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE));
  }
  const bool released = PromptYesNo("Mechanism RELEASED fully?");

  // Re-stow before reporting, whatever the operator answered.
  servo.Write(stowed_deg);
  delay(700);
  Serial.println("re-stowed");

  if (!released) {
    return Fail("release not confirmed (6V min %.2f V) — recalibrate the servo", v6_min);
  }
  if (v6_min < 5.5f) {
    return Fail("released but 6V drooped to %.2f V under load", v6_min);
  }
  return Pass("stow -> release -> stow confirmed, 6V min %.2f V", v6_min);
}

}  // namespace selftest
