# Flight computer bring-up procedure

Board serial: ______   Date: ______   Operator: ______

Ordered checklist for testing a newly assembled PCB. **Do not skip ahead** —
each stage assumes the previous one passed. Record measurements in the blanks.

Firmware: `pio run -e selftest -t upload`, then
`pio device monitor -b 115200`. The serial menu drives everything: `[u]` USB
suite, `[b]` battery suite, `[a]` automated-only, `[p]` guarded pyro menu,
`[s]` re-print summary. Tests for unattached peripherals (NRF24, servos)
answer "n" at the attached? prompt and record SKIP.

## 1. Visual inspection (no power)

- [ ] No solder bridges on regulators U2 (6V buck), U3 (3.3V LDO), U7 (5V LDO)
- [ ] BMP388 (U4) and LSM6DSR (U5) QFN/LGA pads look reflowed, no bridges
- [ ] Pyro FETs Q2-Q7 and reverse-polarity FET Q1: no bridges gate-to-drain.
      **Rev 1:** Q1 is deliberately bypassed (pads 1↔3 shorted) — that bridge
      is intentional, do not remove it. See `.claude/docs/hardware-defects.md`
- [ ] All electrolytic/tantalum caps and diodes oriented correctly
- [ ] No flux blobs / debris across fine-pitch pins

## 2. Multimeter checks (no power)

Resistance from each rail to GND (probe on connector/test point). Exact values
vary with regulator loading; what matters is **no dead short (< a few Ω)**.

- [ ] BAT+ (J2 pin 2) → GND: ______
- [ ] +5V → GND: ______
- [ ] +3.3V → GND: ______
- [ ] +6V → GND: ______
- [ ] PYRO+ (J4/J5 **pin 1**) → GND: ______  and PYRO+ ↔ BAT+ isolated: ______
- [ ] J2 polarity verified against silkscreen before ever connecting a battery.
      **On rev 1 this is the only protection there is** — Q1 is bypassed, so a
      backwards battery destroys the board. Key the connector if you can.

## 3. First USB power-up (no battery, no peripherals)

- [ ] Plug USB. Touch-check regulators U2/U3/U7 — nothing hot
- [ ] Teensy enumerates as a serial port (`pio device list`)
- [ ] Flash the selftest env, open the monitor

Note: on USB power the Teensy VUSB→VIN pad back-feeds the board +5V net, so
the 3.3V rail and all SPI sensors are live. The +5V net also lifts the VIN net
through the AZ1117 LDO's output→input body diode, so the 6V buck runs at max
duty and its rail reads ~4.5-5 V on USB (verified on board #1: 4.61 V). Only
on battery does it regulate at 6.0 V.

## 4. USB suite

Run `[u]` (or `[a]` for automated-only first). Attach NRF24 on J1
first if testing it, answer "n" to skip otherwise.

- [ ] 3V3 rail: ______ V (window 3.15-3.45)
- [ ] 5V rail: ______ V (window 4.4-5.3 on USB)
- [ ] 6V rail: ______ V (< 0.5 or 3.5-5.3 on USB — see note above)
- [ ] BMP388 CHIP_ID / LSM6DSR WHO_AM_I pass
- [ ] Baro + IMU data sanity pass (board at rest)
- [ ] IMU INT1/INT2, baro INT pass
- [ ] RGB LED, signal LEDs, buzzer confirmed
- [ ] Pyro logic-level test reports SKIP ("pyro disabled") — a PASS here means
      `PYRO_PRESENT` was re-enabled; stop and fix before continuing
- [ ] NRF24: pass / SKIP    I2C scan: ______
- [ ] microSD (onboard Teensy 4.1 slot, card inserted): init pass/fail, write
      ______ MB/s, read ______ MB/s (verified ok / mismatch)

Paste summary block:

```
(paste here)
```

## 5. Battery suite (battery on J2, USB still connected)

- [ ] Multimeter battery voltage at J2: ______ V
- [ ] Firmware-reported VBATT: ______ V — if they differ by more than ~3%,
      correct `DIV_BATT_SCALE` in `include/pins.h` and note it here
- [ ] 6V buck: ______ V (window 5.7-6.3)
- [ ] 5V LDO on battery: ______ V (window 4.75-5.25)
- [ ] Nozzle servo J6 sweep confirmed (6V min during sweep: ______ V)
- [ ] Nozzle servo J7 sweep confirmed (6V min during sweep: ______ V)
      — on a board without a saved mount and calibration both cover 60–120° only.
      Otherwise the full deflection of the saved mount, but never past the limits
      of the servo; J6 of a polar mount covers everything between its limits
- [ ] Deploy servo (signal on J9 TX through 220 Ω, +6 V and GND from J7) stow → release → stow confirmed (6V min: ______ V)
      — uses the saved calibration, see below: stowed ____ °, released ____ °
- [ ] Nothing hot after several minutes on battery

Paste summary block:

```
(paste here)
```

### Servo calibration

Needs the flight firmware and battery power. Do it from the ground station; the
board keeps the result in its EEPROM, and flight firmware and selftest both use
it. The numbers in the firmware (`DefaultCal()` in `src/actuators/servos.h`) are
only defaults, for a servo that has no saved calibration.

Choose the mount first: J6 and J7 have a calibration for each kind, and a polar
rocket on a board set to XY steers in the wrong directions. Set the limits of a
servo before moving it far: nothing drives it past them, so they are what protects
the linkage.

- [ ] Mount: XY / polar, limit ______ °, for a polar one turn speed ______ °/s
      (no faster than J6 can turn it with the motor in place)
- [ ] Limits of the servos, inside the mechanical stops: parachute ____–____ °,
      J6 ____–____ °, J7 ____–____ °
- [ ] Servos calibrated: parachute stowed ____ °, released ____ °; J6 centre
      ____ °, ratio ____, direction ____; J7 centre ____ °, ratio ____,
      direction ____
- [ ] CMD_SERVO_TEST with +x deflects the nozzle end towards body +x, with +y
      towards body −y, with either mount
- [ ] Gimbal sweep test from the ground station: first ±limit in x, then in y,
      without touching a stop. On a polar mount J6 turns the plane in between
- [ ] After switching the power off and on, the ground station still shows the
      mount and all three calibrations as stored
- [ ] Checked again after uploading new firmware: an upload should leave the
      EEPROM alone, but the Teensy's 15-second restore erases it. Also, a
      firmware with another record layout starts from the defaults
- [ ] Battery suite repeated: the selftest prints "Mount: ..., saved" and
      "Calibration: saved one" with the right limits for each servo

## 6. Pyro — SKIPPED on rev 1 hardware

Pyro is disabled (`pins::PYRO_PRESENT == false`). Q2–Q7 have swapped
gate/source/drain, so the channels cannot fire and any `ARM_x`/`FIRE_x`
assertion would sink ~30 mA / ~26 mA into a Teensy pin. See
`.claude/docs/hardware-defects.md` HW-001/HW-002.

- [ ] `[p]` menu entered and confirmed it refuses with the "PYRO DISABLED"
      banner (this is the expected result — it is a check that the guard works)
- [ ] Never connect an igniter to J4/J5 on a rev 1 board

The original procedure below applies **only** to a corrected board spin where
the FET pinout is fixed and `PYRO_PRESENT` has been set back to `true`.

<details>
<summary>Pyro procedure for a corrected board (do not run on rev 1)</summary>

Setup: 2S (+8.4V) main battery on J2 — the pyro high side is fed from VIN,
there is no separate pyro battery input. **Test load only** (spare e-match or
~1-4.7 Ω resistor) in a safe enclosure. Never a live charge on the bench. USB
connected for the serial menu.

- [ ] safety.md read; test load only; area clear
- [ ] Enter `[p]`, type `PYRO ENABLE`, acknowledge the three preconditions
- [ ] `c1` continuity: CONT_1 = ______ V   `c2`: CONT_2 = ______ V
      (record these — they calibrate the continuity threshold in
      `src/selftest/tests_pyro.cpp`, currently >= 1.0 V = continuity)
- [ ] Optional fire test `f1`: fired? ______  CONT after: ______ V
- [ ] Optional fire test `f2`: fired? ______  CONT after: ______ V
- [ ] Exit menu — verify "channels disarmed" printed

</details>

## Sign-off

All stages complete, failures resolved or ticketed: ____________________
