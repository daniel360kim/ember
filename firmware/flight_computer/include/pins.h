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

// No GPS is fitted. Its header net TX_GPS (J9 pin 6) is Arduino pin 0, which
// DEPLOY_SERVO uses, so never call Serial1.begin(): it would take over the pin.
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
// hardware-PWM capable, as actuators::ServoOutput needs.
static constexpr uint8_t SERVO_1 = 18;
static constexpr uint8_t SERVO_2 = 19;

// The two servos that move the nozzle (TVC). On an XY mount J6 deflects it in x
// and J7 in y; on a polar one J6 turns the plane in which J7 tilts it. The
// ground station says which it is (CMD_MOUNT_SET), see src/actuators/mount.h.
static constexpr uint8_t NOZZLE_SERVO_J6 = SERVO_1;
static constexpr uint8_t NOZZLE_SERVO_J7 = SERVO_2;

// Parachute deployment servo. Replaces the pyro channels (see
// .claude/docs/hardware-defects.md HW-003); J6 and J7 are both used
// by the TVC gimbal. The signal comes from the pad silkscreened TX on the aux
// header (J9 pin 6, net TX_GPS), which the PCB routes to Arduino pin 0
// (FlexPWM1.1 X, hardware PWM as well). That path has no series resistor on the
// board: fit 220R in line. Take +6V and GND from J7, never the J9 + pins,
// which are 3.3V. Like J6/J7 the servo only moves on battery power.
static constexpr uint8_t DEPLOY_SERVO = 0;

// Deployment servo travel, degrees. Only DEFAULTS, for a board whose EEPROM
// holds no calibration of this servo (src/actuators/calibration.h). Calibrate
// against the actual release mechanism from the ground station before any
// flight. STOWED must be the position that holds the chute captive.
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
