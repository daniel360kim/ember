# Flight computer firmware

PlatformIO project for the Ember rocket flight computer: Teensy 4.1, Arduino
framework. Sensors: BMP388 baro (SPI), LSM6DSR IMU (SPI), NRF24L01
telemetry (SPI), 2x pyro channels, RGB status LED, buzzer. Pinout reference:
`PINOUT.md`.

## Rev 1 board status — read before touching hardware-facing code

All seven MOSFETs on the rev 1 PCB have swapped gate/source/drain (a symbol /
footprint pinout mismatch). Consequences that firmware must respect:

- **Pyro is disabled** (`pins::PYRO_PRESENT == false`). The channels cannot
  fire, but asserting `ARM_x`/`FIRE_x` sinks ~30 mA / ~26 mA into a Teensy
  pin. Never re-enable on a rev 1 board.
- **Parachute deployment is a servo on J9 TX** (`pins::DEPLOY_SERVO`, Arduino 0).
  J6/J7 move the nozzle, on an XY or a polar mount.
- **Q1 is bypassed**, so there is **no reverse-polarity protection** — a
  backwards battery on J2 destroys the board.

Full detail, evidence and the respin fix: `.claude/docs/hardware-defects.md`.

## Build / flash / monitor

Use the `flash` skill, or directly:
```
~/.platformio/penv/bin/pio run                       # build
~/.platformio/penv/bin/pio run -t upload              # build + flash
~/.platformio/penv/bin/pio device monitor -b 115200   # serial monitor
~/.platformio/penv/bin/pio test                       # unit tests (test/)
```

## Code style

- C++17, `.clang-format` at repo root (Google-based, 100 col) — run
  `clang-format -i` on touched files. Teensy 4.1 supports the C++ stdlib
  freely (`<algorithm>`, `<array>`, `<optional>`, etc.) — prefer it over
  hand-rolled containers/utilities.
- `static constexpr` for pin numbers and hardware constants, not `#define`.
- Keep `setup()`/`loop()` thin; put sensor/subsystem logic in their own
  files under `src/` as the project grows past the current single-file
  stage.

## Nozzle mount, servo calibration and limits

The nozzle hangs in one of two mounts (CMD_MOUNT_SET): XY, where J6 deflects x and
J7 y, or polar, where J6 turns the plane in which J7 tilts the nozzle. Everything
above the actuators works with x and y; `NozzleMount` in `src/actuators/mount.h`
makes mount angles of them. Its five steps are written down in
`ground_station/docs/protocol.md`, and the simulator does the same: change all
three or none.

The ground station calibrates the servos (CMD_CAL_SET). J6 and J7 have a
calibration for each kind of mount. Part of every calibration are the limits of
the servo, and `ServoOutput::Write()` is the one place that enforces them, for
everything that moves a servo. Do not add a way around it.

The board keeps mount and calibrations in its EEPROM. `setup()` loads them before
the servos are attached; the selftest uses them as well. `DefaultCal()` in
`src/actuators/servos.h` has the numbers for a servo without a valid record.
Validation and record layout: `src/actuators/calibration.h`. Bump `kCalLayout` or
`kMountLayout` when a record changes; what boards have stored then counts as none.

## Safety-critical code

Pyro/arming logic gets extra scrutiny — see `.claude/docs/safety.md`
before touching anything related to `FIRE_x`/`ARM_x`. The deployment servo
(`DEPLOY_SERVO`) now carries the recovery event and gets the same scrutiny.

## Ground station

`ground_station/` is a local web application that connects over USB serial, and
over the NRF24 link through the ground radio (`firmware/ground_radio`). Both carry the same
framed and versioned messages, decoupled from the transport. Read
`.claude/docs/ground-station.md` before changing telemetry or command handling,
and keep `ground_station/docs/protocol.md` and `src/ember_gs_sim` in step.

## Hardware schematics

The KiCad sources under `hardware/pcb/flight_computer/*.kicad_sch` are the
authority, not the PDF export. When a symbol's pin numbering matters, check it
against the real part's package pinout — `Simulation_SPICE:*` symbols are
simulation-only, carry no footprint contract, and must never be given a
`Footprint` property. That mismatch is what caused the rev 1 FET defect.

## Commits

Guidance-only workflow (no auto-commit) — see `.claude/docs/commits.md`.
