# Ember ground station

Desktop GUI (PySide6 + pyqtgraph) for the Ember TVC rocket flight computer:
live telemetry plots, command console with safety confirmations, PID tuning,
ground-test tools, raw packet inspector, and SD log download.

Speaks the framed binary protocol defined by
`firmware/flight_computer/include/protocol.h` (mirrored in
`docs/protocol.md`, golden vectors in `shared/test_vectors.json`).

## Setup

Requires Python >= 3.11. With [uv](https://docs.astral.sh/uv/):

```sh
cd ground_station
uv venv
uv pip install -e '.[dev]'
```

Without uv:

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

## Run

```sh
uv run ember-gs            # or .venv/bin/ember-gs
```

Pick a connection mode in the toolbar:

- **Serial** — choose the flight computer's (or NRF24 relay's) COM port,
  115200 baud by default.
- **Simulator** — no hardware needed; an in-process flight model answers
  commands and streams telemetry. Arm it, and it "launches" 5 s later.
- **Replay** — play back a recorded `.embr` telemetry file with original
  timing.

Headless smoke test (also used by CI):

```sh
QT_QPA_PLATFORM=offscreen uv run python -m ember_gs.main --smoke
```

## Tests

```sh
uv run pytest
```

Protocol tests validate against `shared/test_vectors.json` — the same golden
frames the firmware's native tests use.

## Layout

- `src/ember_proto/` — pure-Python wire protocol (no Qt): CRC, framing,
  message dataclasses.
- `src/ember_gs/` — the GUI: `core/` (transports, link thread, commander,
  recorder, log store) and `ui/` (dock panels).
- `src/ember_gs_sim/` — toy flight model backing the simulator transport.
