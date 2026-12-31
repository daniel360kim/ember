# Ground station: rules for telemetry and commands

`ground_station/` in this repository is the program on the computer: a local web
application that talks over a serial port. The messages are in
`include/protocol.h` and described in `ground_station/docs/protocol.md`. It has
two connection scenarios that should look identical to it (the receiver of the
second is `firmware/ground_radio`):

- **USB mode** — GUI's host PC opens the Teensy's USB-serial port directly.
- **Telemetry mode** — a second board (NRF24 receiver) sits between the
  flight computer and the GUI's host PC, forwarding whatever it receives over
  its own USB-serial link. The GUI just points at a different COM port; it
  does not need to know which mode it's in.

That equivalence only holds if firmware treats USB serial and the NRF24 link
as two transports for the **same** message format — write flight software
with that in mind:

- **Define telemetry as framed, versioned, typed messages, not ad hoc
  `Serial.printf` text.** A binary struct-with-checksum (or COBS-framed
  packet) that can be emitted identically over `Serial` and over the NRF24
  radio is what lets one GUI parser handle both modes. Free-text debug prints
  are fine for `pio device monitor` but shouldn't be the thing the GUI parses.
- **Keep telemetry emission decoupled from the transport.** A function that
  builds a telemetry frame from current state shouldn't care whether it's
  about to go out over `Serial.write` or `RF24::write` — same discipline as
  keeping sensor/subsystem logic out of `setup()`/`loop()` (see `CLAUDE.md`).
- **Commands flow the same way in reverse.** The GUI will want to send
  commands (e.g. request a status snapshot, trigger a test routine) over
  either transport. Give commands a typed/framed format too, and dispatch
  them through one handler regardless of which `Stream`-like source they
  arrived on.
- **Version the frame format.** The GUI and firmware will be developed by
  different agents/sessions and can drift out of sync — include a format
  version byte/field so a mismatch is detectable instead of silently
  misparsed.
- **Radio bandwidth is much lower than USB.** Don't design the "one true"
  telemetry frame at USB-serial verbosity and assume it'll fit over NRF24 —
  keep it compact (or plan a reduced-rate/subset mode for the radio path) from
  the start rather than retrofitting later.
- Pyro/deploy commands arriving over *either* transport still go through the
  full safety discipline in `.claude/docs/safety.md` — a GUI "fire" button is
  not exempt from the arm/fire distinction or precondition checks.

The frame format is version 2 of `protocol.h`. This doc records the constraint
behind it (single format, dual transport), so that a change does not
accidentally paint the firmware into a USB-only corner.
