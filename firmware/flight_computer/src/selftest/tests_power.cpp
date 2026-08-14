#include "pins.h"
#include "tests.h"

namespace selftest {

namespace {

bool BatteryPresent() {
  return ReadRailVolts(pins::VDIV_BATT, pins::DIV_BATT_SCALE) > 5.0f;
}

}  // namespace

TestResult TestRail3V3() {
  const float v = ReadRailVolts(pins::VDIV_3V3, pins::DIV_HALF_SCALE);
  if (v >= 3.15f && v <= 3.45f) {
    return Pass("3V3 rail %.2f V", v);
  }
  return Fail("3V3 rail %.2f V (want 3.15-3.45)", v);
}

TestResult TestRail5V() {
  const float v = ReadRailVolts(pins::VDIV_5V, pins::DIV_HALF_SCALE);
  if (BatteryPresent()) {
    // AZ1117-5.0 LDO from battery
    if (v >= 4.75f && v <= 5.25f) {
      return Pass("5V rail %.2f V (battery)", v);
    }
    return Fail("5V rail %.2f V (want 4.75-5.25 on battery)", v);
  }
  // USB back-feed through the Teensy VUSB->VIN pad; droop expected
  if (v >= 4.4f && v <= 5.3f) {
    return Pass("5V rail %.2f V (USB back-feed)", v);
  }
  return Fail("5V rail %.2f V (want 4.4-5.3 on USB)", v);
}

TestResult TestRail6V() {
  const float v = ReadRailVolts(pins::VDIV_6V, pins::DIV_HALF_SCALE);
  if (BatteryPresent()) {
    if (v >= 5.7f && v <= 6.3f) {
      return Pass("6V rail %.2f V", v);
    }
    return Fail("6V rail %.2f V (want 5.7-6.3 on battery)", v);
  }
  // On USB the buck's VIN net is not battery-powered, but the +5V net
  // (back-fed from the Teensy VUSB->VIN pad) lifts VIN through the AZ1117
  // LDO's output->input body diode, so the buck runs at max duty and the
  // rail sits just below the back-fed VIN (~4.5-5 V). Both states are fine.
  if (v < 0.5f) {
    return Pass("6V rail %.2f V (dead on USB)", v);
  }
  if (v >= 3.5f && v <= 5.3f) {
    return Pass("6V rail %.2f V (USB back-feed via 5V LDO, buck at dropout)", v);
  }
  return Fail("6V rail %.2f V on USB (want <0.5 or 3.5-5.3)", v);
}

TestResult TestBattSense() {
  const float v = ReadRailVolts(pins::VDIV_BATT, pins::DIV_BATT_SCALE);
  if (v < 0.5f) {
    return Pass("VBATT %.2f V (no battery)", v);
  }
  if (v >= 6.4f && v <= 8.7f) {
    return Pass("VBATT %.2f V (2S) — compare with multimeter, log in TESTING.md", v);
  }
  return Fail("VBATT %.2f V (want <0.5 no-batt or 6.4-8.7 2S)", v);
}

}  // namespace selftest
