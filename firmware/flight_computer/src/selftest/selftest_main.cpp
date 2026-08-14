// Ember flight computer — PCB bring-up self-test firmware.
// Build/flash: pio run -e selftest -t upload ; monitor at 115200.
// Procedure: see TESTING.md at the repo root.

#include <Arduino.h>
#include <SPI.h>

#include "framework.h"
#include "pins.h"
#include "tests.h"

namespace selftest {

const TestCase kTests[] = {
    // Power rails first
    {"rail-3v3", "3.3V rail ADC", SUITE_USB | SUITE_BATTERY, Kind::AUTO, TestRail3V3},
    {"rail-5v", "5V rail ADC", SUITE_USB | SUITE_BATTERY, Kind::AUTO, TestRail5V},
    {"rail-6v", "6V rail ADC", SUITE_USB | SUITE_BATTERY, Kind::AUTO, TestRail6V},
    {"batt-sense",
     "Battery voltage sense ADC",
     SUITE_USB | SUITE_BATTERY,
     Kind::AUTO,
     TestBattSense},
    // Sensors
    {"baro-whoami",
     "BMP388 WHO_AM_I (raw SPI)",
     SUITE_USB | SUITE_BATTERY,
     Kind::AUTO,
     TestBaroWhoAmI},
    {"imu-whoami",
     "LSM6DSR WHO_AM_I (raw SPI)",
     SUITE_USB | SUITE_BATTERY,
     Kind::AUTO,
     TestImuWhoAmI},
    {"baro-data", "BMP388 data sanity", SUITE_USB | SUITE_BATTERY, Kind::AUTO, TestBaroData},
    {"imu-data",
     "LSM6DSR data sanity (at rest)",
     SUITE_USB | SUITE_BATTERY,
     Kind::AUTO,
     TestImuData},
    {"imu-int",
     "LSM6DSR INT1/INT2 lines",
     SUITE_USB | SUITE_BATTERY,
     Kind::AUTO,
     TestImuInterrupts},
    {"baro-int",
     "BMP388 INT line (DRDY)",
     SUITE_USB | SUITE_BATTERY,
     Kind::AUTO,
     TestBaroInterrupt},
    // Comms
    {"nrf24", "NRF24L01 presence + readback", SUITE_USB | SUITE_BATTERY, Kind::CONFIRM, TestNrf24},
    {"gps-nmea", "GPS NMEA on Serial1", SUITE_USB | SUITE_BATTERY, Kind::CONFIRM, TestGpsNmea},
    {"i2c-scan", "Aux I2C (Wire1) bus scan", SUITE_USB | SUITE_BATTERY, Kind::AUTO, TestI2CScan},
    // Storage — onboard Teensy 4.1 microSD slot, 4-bit SDIO via SdFat
    {"sd-init", "microSD init (SDIO)", SUITE_USB | SUITE_BATTERY, Kind::AUTO, TestSdInit},
    {"sd-write", "microSD write speed (4 MB)", SUITE_USB | SUITE_BATTERY, Kind::AUTO, TestSdWriteSpeed},
    {"sd-read", "microSD read speed + verify", SUITE_USB | SUITE_BATTERY, Kind::AUTO, TestSdReadSpeed},
    // Indicators
    {"rgb-led", "RGB LED walk", SUITE_USB | SUITE_BATTERY, Kind::CONFIRM, TestRgbLed},
    {"signal-led", "Signal LEDs blink", SUITE_USB | SUITE_BATTERY, Kind::CONFIRM, TestSignalLeds},
    {"buzzer", "Buzzer tone sweep", SUITE_USB | SUITE_BATTERY, Kind::CONFIRM, TestBuzzer},
    // Pyro logic-level (Level 1, no pyro battery, FIRE never driven).
    // SKIPs on rev 1 hardware — see .claude/docs/hardware-defects.md HW-002.
    {"pyro-logic", "Pyro logic-level (no pyro battery)", SUITE_USB, Kind::AUTO, TestPyroLogicLevel},
    // Battery-only (servo rail is the +6V buck)
    {"servo-1", "Servo 1 sweep (J6)", SUITE_BATTERY, Kind::CONFIRM, TestServo1},
    {"servo-2", "Servo 2 sweep (J7)", SUITE_BATTERY, Kind::CONFIRM, TestServo2},
    {"deploy", "Parachute deploy servo (J6)", SUITE_BATTERY, Kind::CONFIRM, TestDeployServo},
};
const size_t kTestCount = sizeof(kTests) / sizeof(kTests[0]);

}  // namespace selftest

using namespace selftest;

void setup() {
  // SAFETY (.claude/docs/safety.md): pyro outputs to a known-safe state before
  // anything else. Write LOW *before* pinMode so the pins never glitch high.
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
  pinMode(pins::BUZZER, OUTPUT);
  digitalWrite(pins::LED_R, LOW);
  digitalWrite(pins::LED_G, LOW);
  digitalWrite(pins::LED_B, LOW);
  digitalWrite(pins::LED_SIGNAL, LOW);

  pinMode(pins::CS_BARO, OUTPUT);
  pinMode(pins::CS_IMU, OUTPUT);
  digitalWrite(pins::CS_BARO, HIGH);
  digitalWrite(pins::CS_IMU, HIGH);
  pinMode(pins::INT_BARO, INPUT);
  pinMode(pins::INT_IMU_1, INPUT);
  pinMode(pins::INT_IMU_2, INPUT);

  Serial.begin(115200);
  while (!Serial && millis() < 5000) {
  }
  analogReadResolution(12);
  analogReadAveraging(16);
  SPI.begin();
  Serial1.begin(9600);  // GPS default baud

  Serial.println();
  Serial.println("Ember FC self-test ready.");
}

void loop() {
  PrintMenu();
  FlushInput();
  // Read one command line (single char or a number).
  char buf[8] = {0};
  size_t len = 0;
  while (true) {
    if (!Serial.available()) {
      continue;
    }
    const char c = Serial.read();
    if (c == '\r' || c == '\n') {
      if (len > 0) {
        break;
      }
      continue;
    }
    if (len < sizeof(buf) - 1) {
      buf[len++] = c;
      Serial.print(c);
    }
  }
  Serial.println();

  if (strcmp(buf, "u") == 0) {
    RunSuite(SUITE_USB);
  } else if (strcmp(buf, "b") == 0) {
    const float vbatt = ReadRailVolts(pins::VDIV_BATT, pins::DIV_BATT_SCALE);
    if (vbatt < 5.0f) {
      Serial.printf("VBATT reads %.2f V — battery not detected.\n", vbatt);
      if (!PromptYesNo("Run battery suite anyway?")) {
        return;
      }
    }
    RunSuite(SUITE_BATTERY);
  } else if (strcmp(buf, "a") == 0) {
    RunSuite(SUITE_USB, /*automated_only=*/true);
  } else if (strcmp(buf, "l") == 0) {
    ListTests();
  } else if (strcmp(buf, "p") == 0) {
    PyroMenu();
  } else if (strcmp(buf, "s") == 0) {
    PrintSummary();
  } else if (buf[0] >= '1' && buf[0] <= '9') {
    RunSingle(static_cast<size_t>(atoi(buf)) - 1);
  } else {
    Serial.println("unknown command");
  }
}
