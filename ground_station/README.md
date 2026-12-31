# Ember ground station

The program on the computer next to the rocket: live values, preflight checks, servo calibration, controller gains, recordings
and SD logs. It looks like Ember Studio and works like it: a small program on your computer, and pages in the browser. Nothing
goes to the internet, except to the assistant if you set one up.

## Start

You need [uv](https://docs.astral.sh/uv/). On Windows, macOS and Linux:

```sh
cd ground_station
uv run ember-gs
```

The browser opens. Plug the flight computer in over USB; it connects by itself. Close other programs that use the port, such as
the serial monitor of PlatformIO.

Without a board, press "Use the simulated board", or start with `uv run ember-gs --sim`. The simulated board can be leaned,
launched, unplugged and broken, and its nozzle mount can be calibrated like a real one.

| Option | |
| --- | --- |
| `--port COM5` | Connects to this port |
| `--sim` | Connects to the simulated board |
| `--data FOLDER` | Where recordings, logs and gain sets are kept. Otherwise `Ember/Ground Station` in your home folder, or `EMBER_GS_DATA` |
| `--http-port 8123` | Address of the pages, otherwise 8100 |
| `--no-browser` | Does not open the browser |

## Over the radio

The ground radio is the MotorStand PCB with an nRF24L01 module; wiring and upload are in
[firmware/ground_radio](../firmware/ground_radio/README.md). It appears under the ports as "Ground radio". With only one of the
two boards plugged in, the station connects by itself; with both, choose one. Over the radio there is less telemetry (20 a second
instead of 50), no SD card download and no servo angles as commanded. Calibrate servos over USB.

## The firmware that belongs to it

```sh
cd firmware/flight_computer
pio run -e teensy41 -t upload
```

It speaks version 2 of the [protocol](docs/protocol.md): the board keeps the calibration of its servos and the kind of mount, X/Y
or polar. Older firmware works too, but then the calibration stays in its source and only an X/Y mount is known.

## First steps with a new rocket

1. **Servos**: choose the mount (X/Y or polar) and save it. Connect the battery, take the motor out.
2. **Calibrate the nozzle** goes through it step by step: put the horn on, make the nozzle straight, measure how far it moves, set
   the limits, save, and check that it steers the right way. A phone with a level app is enough to measure.
3. **Calibrate the parachute servo**: the angle that holds and the angle that releases.
4. **Gains**: write the ones that you found in Ember Studio. The board forgets them when it is switched off.
5. **Preflight** shows what is not in order, and why. **Override** takes a check off the count when you know better; it stays in sight
   and ends when you connect again. Only a sensor that does not answer cannot be overridden, because the board itself refuses to arm.

## Pages

| | |
| --- | --- |
| Flight | Altitude, climb rate, tilt, phases, charts, the rocket in 3D |
| Preflight | Checks, self tests, your own list, arming |
| Servos | Exact angles, limits, calibration, steering check, parachute |
| Gains | Both axes, compared with what the board has; sets with names |
| Flights | Every connection is recorded. Logs from the SD card, charts, playback, export |
| Link | Events and every message on the cable |

Arming asks you to type ARM, releasing the parachute asks for DEPLOY. DISARM is at the top right of every page, or Ctrl/Cmd and
the period key.

## Assistant

Optional. It can explain what the board says, look at recordings and prepare commands; whatever moves something you confirm
yourself. It needs a model:

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

A key, another service or another model goes into `.env`; see [.env.example](.env.example). What you ask and what it looks up is
sent to that service.

## Work on it

```sh
uv run --extra dev pytest          # the server, the simulated board, the protocol
cd web && npm install && npm test  # the pages
npm run build                      # writes src/ember_gs/static, which is committed
```

[docs/design.md](docs/design.md) says how it is built and why, [web/README.md](web/README.md) how the pages are made.
