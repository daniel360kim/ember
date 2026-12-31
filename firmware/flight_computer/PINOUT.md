# Flight Computer Pinout Reference

Source: `hardware/pcb/flight_computer/*.kicad_sch` (KiCad schematic source, read directly — not the PDF export).
MCU: Teensy 4.1 (U6, symbol `teensy:Teensy4.1`, sheet `mcu.kicad_sch`).
Regenerate this file if the hardware changes — pin numbers below were verified against the symbol's `(pin ...)` definitions and hierarchical label coordinates in `mcu.kicad_sch`, not eyeballed from a render, so they should be treated as authoritative as of this writing.

## Teensy 4.1 (U6) pin assignments

"Net" is the schematic net name (also used as the hierarchical label / firmware-facing signal name). Unconnected pins are marked "—".

> **Rev 1 defect:** all seven board MOSFETs (Q1–Q7) have swapped
> gate/source/drain. Pyro is disabled, Q1 is bypassed (no reverse-polarity
> protection), and parachute deployment moved to a servo on J9 TX. See
> `.claude/docs/hardware-defects.md` before wiring anything to this board.

**Package pins are NOT Arduino digital pin numbers.** Firmware must use the Arduino digital numbers, which come from the symbol pin *names* (e.g. package pin 35 is named `13_SCK_LED` — Arduino digital 13). The authoritative firmware-facing mapping lives in `include/pins.h`; highlights: SPI is the Teensy default bus (MOSI=11, MISO=12, SCK=13), the parachute servo is 0 (J9 TX), aux I2C is Wire1 (SCL1=16, SDA1=17).

| Teensy pin | Net | Notes |
|---|---|---|
| 1 | GND | Ground |
| 2 | TX_GPS | **Parachute servo signal**, J9 pin 6 (Arduino 0 / RX1) |
| 3 | RX_GPS | J9 pin 4, unused (Arduino 1 / TX1) |
| 4-7 | — | Not connected |
| 8 | CS_BARO | Barometer (BMP388) CS |
| 9 | INT_BARO | Barometer (BMP388) INT |
| 10 | INT_IMU_2 | IMU (LSM6DSR) INT2 |
| 11 | CS_IMU | IMU (LSM6DSR) CS |
| 12 | INT_IMU_1 | IMU (LSM6DSR) INT1 |
| 13 | MOSI | Shared SPI MOSI (baro + IMU), hardware SPI pin |
| 14 | MISO | Shared SPI MISO (baro + IMU), hardware SPI pin |
| 15 | 3V3 | Not net-connected (pin unused as power pin here) |
| 16-19 | — | Not connected |
| 20 | BUZZER | Buzzer (BZ1) drive, via R20 1K |
| 21 | LED_SIGNAL | Status LED signal input (D8/D9 indicator pair) |
| 22 | CE_NRF | NRF24L01 (telemetry) CE |
| 23 | CNS_NRF | NRF24L01 (telemetry) CSN |
| 24 | INT_NRF | NRF24L01 (telemetry) IRQ |
| 25 | FIRE_1 | Pyro channel 1 FIRE control |
| 26 | ARM_1 | Pyro channel 1 ARM control |
| 27 | ARM_2 | Pyro channel 2 ARM control |
| 28 | FIRE_2 | Pyro channel 2 FIRE control |
| 29 | LED_B | RGB status LED, blue channel |
| 30 | VDIV_3V3 | 3.3V rail voltage-divider sense (ADC) |
| 31 | VDIV_6V | 6V rail voltage-divider sense (ADC) |
| 32 | CONT_2 | Pyro channel 2 continuity sense |
| 33 | CONT_1 | Pyro channel 1 continuity sense |
| 34 | GND | Ground (fixed GND pin, not GPIO) |
| 35 | SCK | Shared SPI clock (baro, IMU, NRF24), hardware SPI pin |
| 36 | LED_R | RGB status LED, red channel |
| 37 | LED_G | RGB status LED, green channel |
| 38 | SCL | I2C clock (aux port) |
| 39 | SDA | I2C data (aux port) |
| 40 | SERVO_1 | Nozzle servo J6 PWM signal |
| 41 | SERVO2 | Nozzle servo J7 PWM signal |
| 42 | VDIV_BATT | Raw battery rail voltage-divider sense (ADC) |
| 43 | VDIV_5V | 5V rail voltage-divider sense (ADC) |
| 44 | GND | Ground |
| 45 | — | Not connected |
| 46 | 3V3 | Teensy 3.3V regulated output (250 mA max) |
| 47 | GND | Ground |
| 48 | VIN | Main input power, 3.6-5.5V (from board 5V regulator) |
| 49 | VUSB | +5V (USB) |
| 50 | VBAT | Coin-cell backup, not user-wired |
| 51 | 3V3 | Not user-wired |
| 52 | GND | Not user-wired |
| 53 | PROGRAM | Not user-wired |
| 54 | ON_OFF | Not user-wired |
| 55-59 | USB Host (5V, D-, D+, GND, GND) | Not user-wired |
| 60-65 | Ethernet (R+, LED, T-, T+, GND, R-) | Not user-wired |
| 66-67 | USB Device (D-, D+) | Tied to GND per schematic (unused) |

Note the SPI bus (MOSI=13, MISO=14, SCK=35) is shared by the barometer, IMU, and NRF24 radio, each selected via its own CS/CSN line (`CS_BARO`=8, `CS_IMU`=11, `CNS_NRF`=23).

## Peripherals

### Barometer — BMP388 (U4), SPI, sheet `barometer.kicad_sch`
| Chip pin | Signal | Net | Teensy pin |
|---|---|---|---|
| 2 | SCK | SCK | 35 |
| 4 | SDI | MOSI | 13 |
| 5 | SDO | MISO | 14 |
| 6 | CSB | CS_BARO | 8 |
| 7 | INT | INT_BARO | 9 |
| 1, 10 | VDDIO, VDD | +3.3V | — |
| 3, 8, 9 | VSS | GND | — |

### IMU — LSM6DSR (U5), SPI, sheet `imu.kicad_sch`
| Chip pin | Signal | Net | Teensy pin |
|---|---|---|---|
| 1 | SDO/SA0 | MISO | 14 |
| 4 | INT1 | INT_IMU_1 | 12 |
| 9 | INT2 | INT_IMU_2 | 10 |
| 12 | CS | CS_IMU | 11 |
| 13 | SCK | SCK | 35 |
| 14 | SDA (SDI) | MOSI | 13 |
| 8 | VDD | +3.3V | — |
| 5, 6, 7 | VDDIO/GND | GND | — |

Note: the LSM6DSR pin labels "SDA"/"SCK" are its SPI-mode pin names (the part is wired for SPI, not I2C, on this board) — don't confuse with the Teensy I2C `SDA`/`SCL` net used by the aux port.

### Telemetry radio — NRF24L01 (J1 module header), sheet `telemetry.kicad_sch`
| Module pin | Signal | Net | Teensy pin |
|---|---|---|---|
| 1 | GND | GND | — |
| 2 | VCC | +3.3V | — |
| 3 | CE | CE_NRF | 22 |
| 4 | CSN | CNS_NRF | 23 |
| 5 | SCK | SCK | 35 |
| 6 | MOSI | MOSI (sheet-local name `SDI`) | 13 |
| 7 | MISO | MISO (sheet-local name `SDO`) | 14 |
| 8 | IRQ | INT_NRF | 24 |

Note: the telemetry sheet names these lines from the radio's perspective (`SDI` = data into the radio, `SDO` = data out of it). Wire-traced at the top level: MCU `MOSI` connects to the `SDI` sheet pin and MCU `MISO` to `SDO` — the radio shares the same physical SPI bus as the barometer and IMU.

### Aux port (J9, 8-pin header)
| Pin | Signal |
|---|---|
| 1 | +3.3V |
| 2 | +3.3V |
| 3 | SCL |
| 4 | RX_GPS (silkscreen RX) |
| 5 | SDA |
| 6 | TX_GPS (silkscreen TX) — **parachute servo signal** |
| 7 | GND |
| 8 | GND |

**Pin 6 (TX) carries the parachute servo signal** (`pins::DEPLOY_SERVO`, Teensy pin 2 = Arduino 0). It has no series resistor on the board, so fit 220 Ω in line. Take the servo's +6V and GND from J7: the J9 + pins are 3.3 V and cannot run a servo. No GPS is fitted, and one cannot share this header while the servo uses it.
Aux I2C: SCL = Teensy pin 38, SDA = Teensy pin 39.

### Pyro channels (J4 = Pyro 1, J5 = Pyro 2), sheet `pyro.kicad_sch`

> **DISABLED on rev 1** — Q2–Q7 have swapped gate/source/drain. The channels
> cannot fire and asserting `ARM_n`/`FIRE_n` damages Teensy pins. Deployment is
> the servo on J9 TX. See `.claude/docs/hardware-defects.md`.

Each channel: 2-pin JST (PYRO+, PYRO−) **output to the igniter**, fed from the main VIN rail (nominally 8.4V from the 2S pack — there is no separate pyro battery input on this board), switched by a high-side PFET (Q2/Q6, AO3401A) gated by a 2N7002 (Q3/Q5) from the Teensy `ARM_n` signal, plus a low-side FET (Q4/Q7, AO3400A) gated by `FIRE_n` for the fire pulse. `CONT_n` is a continuity-sense line (through a 4.7k/10k divider + BAT54 diode) fed back to the Teensy.

| Connector | Pin 1 | Pin 2 |
|---|---|---|
| J4 (Pyro 1) | PYRO+ | PYRO− |
| J5 (Pyro 2) | PYRO+ | PYRO− |

| Channel | ARM (Teensy) | FIRE (Teensy) | CONT readback (Teensy) |
|---|---|---|---|
| 1 | ARM_1 = pin 26 | FIRE_1 = pin 25 | CONT_1 = pin 33 |
| 2 | ARM_2 = pin 27 | FIRE_2 = pin 28 | CONT_2 = pin 32 |

Intended firing sequence (not achievable on rev 1): assert `ARM_n` (enables high-side FET) → check `CONT_n` for continuity → pulse `FIRE_n` (low-side FET) to fire.

### Servo outputs (J6 = Servo 1, J7 = Servo 2), sheet `servo.kicad_sch`
| Pin | Signal |
|---|---|
| 1 | Signal (PWM, via 220Ω series resistor) |
| 2 | +6V |
| 3 | GND |

Servo 1 signal driven from Teensy pin 40 (`SERVO_1`, Arduino 18, via R29); Servo 2 signal from Teensy pin 41 (`SERVO2`, Arduino 19, via R36). Both Arduino pins are hardware-PWM capable, as `actuators::ServoOutput` needs.

**J6 and J7 move the nozzle.** What each does depends on the mount, a setting of the board (CMD_MOUNT_SET): on an XY mount J6 deflects it in x and J7 in y; on a polar mount J6 turns the plane in which J7 tilts it. The parachute servo takes its signal from J9 TX and shares J7's +6V and GND. The +6V rail is battery-only, so deployment cannot be exercised on USB power.

### microSD — onboard Teensy 4.1 slot

The Teensy 4.1 module has a built-in microSD socket wired to dedicated SDIO
pads on the module itself, separate from the numbered header pins 0-41 in the
table above — it is not part of the flight computer PCB schematic and has no
`pins.h` entry. Firmware accesses it via SdFat's `SdFs::begin(SdioConfig(FIFO_SDIO))`
(4-bit SDIO, no CS line). See `src/selftest/tests_sdcard.cpp` for init/speed
self-tests.

### Status indicators
- **RGB LED (D6)**: driven by Teensy `LED_R` (pin 36), `LED_G` (pin 37), `LED_B` (pin 29), each through a 100Ω current-limit resistor (R33-R35). **Note:** the fitted 5050 part's red and blue dies are swapped relative to these net names (net `LED_R` lights blue, net `LED_B` lights red — verified during bring-up 2026-08-13); `include/pins.h` compensates, so firmware color names are correct.
- **Signal LEDs (D8, D9)**: driven by `LED_SIGNAL` (Teensy pin 21) through R31/R41 (1K).
- **Buzzer (BZ1)**: driven by `BUZZER` (Teensy pin 20) through R20 (1K).

## Power architecture

| Rail | Source | Regulator | Notes |
|---|---|---|---|
| VIN (battery) | J2 BATT_TERMINAL (BAT+) | Reverse-polarity protection FET (Q1, AO3401A) → VOUT | Feeds all regulators. **Rev 1: Q1 bypassed (pads 1–3 shorted) — NO reverse-polarity protection.** |
| +6V | VIN | U2, TPS563201 buck | Powers servos; sensed via `VDIV_6V` = Teensy pin 31 |
| +5V | VIN or J3 5V Terminal | U7, AZ1117-5.0 LDO | Feeds Teensy VIN, 3.3V LDO input; sensed via `VDIV_5V` = Teensy pin 43 |
| +3.3V | +5V | U3, TPS73633 LDO | Powers baro, IMU, NRF24, aux port; sensed via `VDIV_3V3` = Teensy pin 30 |
| VDIV_BATT | VIN | Divider R6/R7 | Raw battery voltage sense; Teensy pin 42 |

(There is no separate pyro battery rail — the pyro high-side FETs are fed from VIN. An earlier revision of this table listed an "+8.4V J4/J5 pyro battery input"; that was wrong. J4/J5 are igniter *outputs*.)

## Connectors summary

| Ref | Function | Pins |
|---|---|---|
| J2 | Battery terminal in | 1=GND, 2=BAT+ |
| J3 | 5V terminal in | 1=GND, 2=+5V |
| J4 | Pyro channel 1 (igniter out) — **disabled, rev 1** | 1=PYRO+, 2=PYRO− |
| J5 | Pyro channel 2 (igniter out) — **disabled, rev 1** | 1=PYRO+, 2=PYRO− |
| J6 | Servo 1 — nozzle: x (XY mount) or plane (polar mount) | 1=Signal, 2=+6V, 3=GND |
| J7 | Servo 2 — nozzle: y (XY mount) or tilt (polar mount) | 1=Signal, 2=+6V, 3=GND |
| J9 | Aux port (I2C, **parachute servo signal on TX**) | see table above |
| J1 | NRF24L01 radio module | see table above |
| H1-H4 | Mounting holes | tied to GND |

---
**Provenance:** the Teensy pin table above was derived from `mcu.kicad_sch` directly — the symbol's `(pin (at rel_x rel_y angle) (name ...) (number ...))` definitions were combined with the U6 symbol placement (`(at 144.78 110.49 0)`) to compute each pin's absolute schematic coordinates, then matched against each `(hierarchical_label ...)`'s coordinates in the same file. This superseded an earlier version of this doc that was hand-transcribed from the PDF render and had several pins off by one. Peripheral chip-pin numbers (BMP388, LSM6DSR, NRF24 module) are still transcribed from the PDF render, not coordinate-verified — treat those as lower-confidence and check the relevant `*.kicad_sch` sheet if precision matters. The telemetry SPI MOSI/MISO net-name mapping is flagged unconfirmed above.
