# Ember ground station GUI

PySide6 + pyqtgraph + pyserial desktop app for the Ember TVC rocket.
src layout: `src/ember_proto` (wire protocol), `src/ember_gs` (app),
`src/ember_gs_sim` (simulator model). Tests in `tests/` (pytest).

## Protocol authority

The wire contract is owned by the firmware:
`firmware/flight_computer/include/protocol.h` is the implementation
authority, `docs/protocol.md` the human-readable mirror, and
`shared/test_vectors.json` the golden frames both sides test against.
Never change the wire format here — any change starts in `protocol.h`,
bumps `PROTOCOL_VERSION`, and updates all three files together.

## Conventions

- `ember_proto` is pure Python: **no Qt imports in `ember_proto`, ever**
  (it is also imported by non-GUI tooling and tests). Keep `ember_gs_sim`
  Qt-free too.
- Qt lives in `ember_gs.ui`; `ember_gs.core` may use QtCore (threads,
  signals) but no widgets.
- All wire structs are little-endian `struct` pack/unpack in
  `ember_proto/messages.py`; add a golden vector when adding a message.
- Safety: arming and deploy-test require typed confirmation dialogs in the
  UI; `Commander.arm()` refuses unconfirmed calls. Do not weaken this.
- Run `uv run pytest` before committing; keep core tests Qt-free.
