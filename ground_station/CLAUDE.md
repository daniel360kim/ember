# Ember ground station

A local web application like Ember Studio. Python (FastAPI) owns the port, the recording and the safety rules; React pages show
its state. Read `docs/design.md` first, and `web/README.md` before touching `web/`.

- `src/ember_proto`: wire protocol. Pure Python, no dependencies.
- `src/ember_gs/core`: everything that knows about the board. No web framework in here.
- `src/ember_gs/server`, `src/ember_gs/assistant`, `src/ember_gs/static` (built from `web`, committed).
- `src/ember_gs_sim`: a flight computer in software that behaves like the firmware, faults included.

## Protocol authority

The firmware owns the wire format: `firmware/flight_computer/include/protocol.h` is the authority, `docs/protocol.md` its readable
mirror, `shared/test_vectors.json` the golden frames that both sides are tested against. A change starts in `protocol.h`, bumps
`PROTOCOL_VERSION` and updates all of them and `ember_proto` together, with a golden frame for a new message. Versions 1 and 2 both
have to keep working.

Numbers that exist twice change together: defaults and limits of the servos and mounts are in `src/actuators/servos.h`,
`calibration.h` and `mount.h` of the firmware, in `ember_gs_sim/board.py`, and in `core/servos.py` as far as it needs them.

## Conventions

- The server decides what is allowed (`core/rules.py`), with a reason in words. The pages have no rules of their own.
- Safety: arming needs the word ARM, whatever can release the parachute the word DEPLOY, in the server too. Do not weaken this,
  also not for the assistant, whose risky actions are questions that the operator answers.
- Nothing just says "error": say what, why and what to do.
- Every quantity that can be set has a field for the exact value.
- What the operator sees after a command comes from the telemetry, not from the acknowledgement.
- `api/types.ts` in `web/src` describes the wire between server and pages. Change both sides together.
- After a change in `web/` run `npm run build`; CI compares `static` with the sources.
- Has to run on Windows and macOS.

## Checks

`uv run --extra dev pytest`, `uv run ember-gs --smoke`, and in `web/`: `npm test`, `npm run build`. Try a change with
`uv run ember-gs --sim`.
