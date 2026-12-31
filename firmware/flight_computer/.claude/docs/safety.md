# Pyro & arming safety guardrails

> **Pyro is DISABLED on rev 1 hardware** (`pins::PYRO_PRESENT == false`).
> All seven board FETs have swapped gate/source/drain, so the channels cannot
> fire and asserting `ARM_x`/`FIRE_x` instead sinks ~30 mA / ~26 mA into a
> Teensy pin. Parachute deployment is a servo on J9 TX — see
> `.claude/docs/hardware-defects.md` (HW-001/002/003) and the deployment
> section at the end of this file.
>
> The rules below still govern the pyro code and must be re-satisfied before
> the flag is ever flipped back on a corrected board.

This board drives two pyrotechnic (ematch/charge) channels (`FIRE_1`/`ARM_1`,
`FIRE_2`/`ARM_2`) plus continuity sensing (`CONT_1`). Bugs here can cause an
unintended ignition or a dud charge — treat this code differently from the
rest of the firmware.

- Never collapse the arm/fire distinction. A channel must only leave `FIRE_x`
  low if `ARM_x` is already asserted and the arming precondition (state
  machine stage, e.g. post-apogee) is checked immediately before the write —
  not cached from an earlier read.
- Default state on boot, brown-out, watchdog reset, and any unhandled error
  path must be **disarmed / not firing**. Don't rely on `pinMode` default
  states — explicitly set fire/arm pins LOW before configuring them as
  outputs.
- Any change to arming logic, the flight state machine, or pyro timing needs
  a design walkthrough in the PR/commit description: what state transitions
  changed and why the new logic can't fire spuriously.
- Don't add convenience shortcuts (e.g. "arm both channels at once", "skip
  continuity check in dev builds") without flagging it explicitly — these
  are exactly the kind of change that's easy to leave in by accident.
- When in doubt, ask before changing anything under `src/pyro/` (or
  equivalent) rather than guessing at intent.

## Servo deployment (`DEPLOY_SERVO`, J9 TX)

The deployment servo now carries the recovery event, so it inherits the same
scrutiny the pyro channels had. A failed deploy is a ballistic descent.

- **Stowed is the safe default.** Command the calibrated stowed angle on boot,
  before arming, and on every error/abort path — the same discipline as
  "disarmed on boot" above. Never leave the servo unpowered-and-uncommanded as
  a substitute for explicitly stowing it.
- **The release precondition is checked immediately before the write**, not
  cached from an earlier state-machine read.
- `DEPLOY_ANGLE_STOWED` / `DEPLOY_ANGLE_RELEASED` in `pins.h` are only the
  **defaults** of a board without a saved calibration. Calibrate against the
  real mechanism from the ground station, and confirm the stowed angle actually
  holds the chute captive before any flight. If the saved calibration is lost,
  the servo stows at the default: CMD_CAL_GET tells which one applies.
- **The limits of the servo cannot get in the way of the release.** `ValidCal()`
  refuses a calibration whose stowed or released angle is outside them, both when
  it arrives and when it is read from the EEPROM. Keep it that way.
- **After a release in flight nothing stows the servo again**, not even an
  error: `DeployServo::released()` guards that. `stowed()` is only what
  telemetry reports.
- The servo runs off the +6 V buck, which is battery-only. Deployment cannot
  be tested on USB power, and a sagging pack degrades servo torque — watch the
  6 V rail in `TestDeployServo()`.
- A servo can be back-driven. Confirm the mechanism holds under expected
  ejection and aero loads, not just on the bench.
- The signal is on J9 TX (Arduino 0, also Serial1 RX). Never call
  `Serial1.begin()`: it would take the pin from the servo.

## Nozzle mount (J6, J7)

- **A board without a stored mount is XY with 5°.** On a polar rocket that steers
  in the wrong directions, and arming is not refused for it. Before a flight check
  the kind and the "stored" flag of MOUNT_DATA, above all after a firmware upload.
- **Everything that moves a servo goes through `ServoOutput::Write()`**, which
  keeps it within its limits. Mount and calibrations change in IDLE only.
