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
  J6/J7 drive the TVC gimbal.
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

## Safety-critical code

Pyro/arming logic gets extra scrutiny — see `.claude/docs/safety.md`
before touching anything related to `FIRE_x`/`ARM_x`. The deployment servo
(`DEPLOY_SERVO`) now carries the recovery event and gets the same scrutiny.

## Ground station GUI (design-ahead)

A separate PySide6 GUI project will connect over USB serial *or* an NRF24
telemetry relay board, and expects both to carry the same message format.
Read `.claude/docs/ground-station.md` before designing telemetry/command
handling — framed & versioned messages decoupled from the transport, not
ad hoc `Serial.printf` debug text.

## Hardware schematics

The KiCad sources under `hardware/pcb/flight_computer/*.kicad_sch` are the
authority, not the PDF export. When a symbol's pin numbering matters, check it
against the real part's package pinout — `Simulation_SPICE:*` symbols are
simulation-only, carry no footprint contract, and must never be given a
`Footprint` property. That mismatch is what caused the rev 1 FET defect.

## Commits

Guidance-only workflow (no auto-commit) — see `.claude/docs/commits.md`.
