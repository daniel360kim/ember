#pragma once

#include <Arduino.h>

// Arduino digital pin numbers for the Ember flight computer, verified against
// the KiCad schematics (mcu.kicad_sch). PINOUT.md tables use Teensy *package*
// pin numbers — do not copy numbers from there without converting.
namespace pins {

// SPI0 — shared bus: BMP388, LSM6DSR, NRF24L01 (Teensy default SPI object)
static constexpr uint8_t SPI_MOSI = 11;
static constexpr uint8_t SPI_MISO = 12;
static constexpr uint8_t SPI_SCK = 13;

// BMP388 barometer
static constexpr uint8_t CS_BARO = 6;
static constexpr uint8_t INT_BARO = 7;

// LSM6DSR IMU
static constexpr uint8_t CS_IMU = 9;
static constexpr uint8_t INT_IMU_1 = 10;
static constexpr uint8_t INT_IMU_2 = 8;

// NRF24L01 telemetry (J1)
static constexpr uint8_t NRF_CE = 30;
static constexpr uint8_t NRF_CSN = 31;
static constexpr uint8_t NRF_IRQ = 32;

// GPS is on Serial1 (RX1 = 0, TX1 = 1) — use the Serial1 object.
// Aux I2C on J9 is Wire1 (SCL1 = 16, SDA1 = 17) — use the Wire1 object.

// Indicators. The fitted RGB 5050 part has its red and blue dies swapped
// relative to the schematic nets (verified on board #1: net LED_R lights
// blue, net LED_B lights red), so these constants are intentionally crossed —
// LED_R here means "the pin that makes the LED red".
static constexpr uint8_t LED_R = 37;  // schematic net LED_B
static constexpr uint8_t LED_G = 15;
static constexpr uint8_t LED_B = 14;  // schematic net LED_R
static constexpr uint8_t LED_SIGNAL = 29;
static constexpr uint8_t BUZZER = 28;

// Servos (J6/J7) — powered from the +6V buck rail, i.e. battery power only.
// Header pin 1 (signal) reaches the Teensy through a 220R series resistor
// (R29 on J6, R36 on J7); pin 2 is +6V, pin 3 is GND. Both pins are
// hardware-PWM capable, so PWMServo works on either.
static constexpr uint8_t SERVO_1 = 18;
static constexpr uint8_t SERVO_2 = 19;

// TVC gimbal servos: X axis on J6, Y axis on J7.
static constexpr uint8_t GIMBAL_SERVO_X = SERVO_1;
static constexpr uint8_t GIMBAL_SERVO_Y = SERVO_2;

// Parachute deployment servo. Replaces the pyro channels (see
// .claude/docs/hardware-defects.md HW-003); moved off J6 to free both servo
// headers for the TVC gimbal. Pin 2 is FlexPWM4.2-capable and otherwise
// unused; the servo is wired externally — signal direct from pin 2 (no series
// resistor on this path), power tapped from the +6V rail, so like J6/J7 it
// only moves on battery power.
static constexpr uint8_t DEPLOY_SERVO = 2;

// Deployment servo travel, degrees. PLACEHOLDERS — calibrate against the
// actual release mechanism and update before any flight. STOWED must be the
// position that holds the chute captive.
static constexpr int DEPLOY_ANGLE_STOWED = 30;
static constexpr int DEPLOY_ANGLE_RELEASED = 150;

// Rail voltage senses (ADC)
static constexpr uint8_t VDIV_BATT = A6;  // pin 20, 18k/10k divider
static constexpr uint8_t VDIV_5V = A7;    // pin 21, 10k/10k divider
static constexpr uint8_t VDIV_3V3 = A14;  // pin 38, 10k/10k divider
static constexpr uint8_t VDIV_6V = A15;   // pin 39, 10k/10k divider

// Pyro channels — read .claude/docs/safety.md before touching anything here.
//
// DISABLED ON REV 1 HARDWARE. Q2..Q7 have swapped gate/source/drain (all seven
// board FETs do — see .claude/docs/hardware-defects.md HW-001/HW-002), which
// leaves Q3/Q5 permanently on. Asserting ARM_x sinks ~30 mA into the Teensy
// pin and FIRE_x sinks ~26 mA through a body diode, both far past the ~4 mA
// per-pin figure. The channels physically cannot fire, so the risk is to the
// MCU, not to the charges.
//
// Keep this false on any rev 1 board. Deployment uses DEPLOY_SERVO instead.
// Pin constants and PyroSafe() stay live so boot-time safing still holds all
// four lines low.
static constexpr bool PYRO_PRESENT = false;

static constexpr uint8_t ARM_1 = 34;
static constexpr uint8_t FIRE_1 = 33;
static constexpr uint8_t CONT_1 = A17;  // pin 41
static constexpr uint8_t ARM_2 = 35;
static constexpr uint8_t FIRE_2 = 36;
static constexpr uint8_t CONT_2 = A16;  // pin 40

// Divider scale factors: ADC volts -> rail volts.
// Verify against a multimeter on first battery power-up (TESTING.md step 5).
static constexpr float DIV_BATT_SCALE = 28.0f / 10.0f;  // 18k/10k
static constexpr float DIV_HALF_SCALE = 2.0f;           // 10k/10k

}  // namespace pins
