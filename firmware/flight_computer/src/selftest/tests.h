#pragma once

#include "framework.h"

namespace selftest {

// tests_power.cpp
TestResult TestRail3V3();
TestResult TestRail5V();
TestResult TestRail6V();
TestResult TestBattSense();

// tests_sensors.cpp
TestResult TestBaroWhoAmI();
TestResult TestImuWhoAmI();
TestResult TestBaroData();
TestResult TestImuData();
TestResult TestImuInterrupts();
TestResult TestBaroInterrupt();

// tests_comms.cpp
TestResult TestNrf24();
TestResult TestGpsNmea();
TestResult TestI2CScan();

// tests_sdcard.cpp — onboard Teensy 4.1 microSD slot, 4-bit SDIO
TestResult TestSdInit();
TestResult TestSdWriteSpeed();
TestResult TestSdReadSpeed();

// tests_indicators.cpp
TestResult TestRgbLed();
TestResult TestSignalLeds();
TestResult TestBuzzer();

// tests_servo.cpp
TestResult TestServo1();
TestResult TestServo2();
TestResult TestDeployServo();  // parachute deployment on J6, stow -> release -> stow

// tests_pyro.cpp — disabled on rev 1, see .claude/docs/hardware-defects.md
TestResult TestPyroLogicLevel();  // Level 1: automated, FIRE never driven
void PyroMenu();                  // Level 2: guarded continuity + fire-into-test-load
void PyroSafe();                  // force FIRE then ARM low on both channels

}  // namespace selftest
