# Ember ground station, version 2

The ground station is a local web application like Ember Studio. A Python process owns the serial
port, the recording, the safety rules and every decision; the browser only shows its state and asks
it to do things. Closing or reloading the page loses nothing.

```
flight computer --USB--> Link (thread) -> Station -> WebSocket /api/live -> pages
                                            |  ^
                           recording, checks   POST /api/command
```

- `src/ember_proto`: wire protocol, pure Python.
- `src/ember_gs/core`: everything that knows about the board. No web framework in here.
- `src/ember_gs/server`: FastAPI application, guard against other web pages, live feed.
- `src/ember_gs/assistant`: the language model with tools.
- `src/ember_gs_sim`: a flight computer in software that behaves like the firmware, faults included.
- `web`: React application. It imports the components of Ember Studio from `simulation/web/src`
  through the alias `@studio`, so both programs look alike and stay alike. `npm run build` writes
  `src/ember_gs/static`, which is committed.

`web/src/api/types.ts` describes everything that crosses the wire between server and browser.

## Rules that do not bend

1. The server decides what is allowed (`core/rules.py`). The page shows the reason next to a
   disabled button; it never has rules of its own.
2. ARM needs the word ARM typed, anything that can release the parachute needs DEPLOY typed. The
   server refuses the command without the word. Disarm is one press, always enabled while a board is
   connected, and is repeated until the telemetry shows it.
3. What the operator sees after a command is what the telemetry says, not what the acknowledgement
   says. The firmware acknowledges some things that it does not do.
4. An old value never looks like a live one. After 1 s without a frame values are dimmed and carry
   their age, after a disconnect they are gone.
5. Everything that arrives is recorded from the first byte, without being asked.
6. Replayed and simulated data is marked on every page.
7. Nothing just says "error". Whatever goes wrong comes with what it is, why, and what to do: every refused command has a
   sentence, a lost link has the reason of the operating system, and when the board is in ERROR the station runs the two
   sensor tests by itself and shows which sensor does not answer (`board.problem`).
8. Every quantity that can be set has a field for the exact value. A slider or a pad is only ever the second way.

## Axes and signs

- Body z is the long axis, towards the nose. The board has no compass: spin about z is relative.
- `lean = [x, y]`, deg: where the nose leans to, in body axes. `tilt` is its size.
- `gimbal = [x, y]`, deg, as the firmware has it. A positive x turns the end of the nozzle towards +x,
  a positive y turns it towards **-y**. The end of the nozzle in body axes is therefore `[x, -y]`,
  and the direction Studio's `RocketPose.gimbal` wants (thrust, in rad) is `[-x, y]`.
- Steering is right when the end of the nozzle points **away** from the side the nose leans to:
  `x = -k lean_x`, `y = +k lean_y`.
- An X/Y mount has the limit on each axis separately, a square. A polar mount has it in every direction, a circle.
- `gimbal`, `jog` and the controller are x and y with both mounts. Only the calibration differs.
- `gimbal` is what the firmware commands after its rate limit. Nothing measures the real nozzle.

## Mounts, calibration and limits

The board is told once in which mount the nozzle hangs, and keeps a calibration for each kind.

| | J6 | J7 |
| --- | --- | --- |
| X/Y (`xy`) | deflects the nozzle in x | deflects it in y |
| Polar (`polar`) | turns the plane in which the nozzle tilts, 180° | tilts it to both sides |

- Servo angle = center + sign * ratio * angle of the mount, never past `low` and `high`: not in a test, not in flight.
- For the rotation of a polar mount the angle is that of the plane, from body +x towards +y; at the center the nozzle
  tilts in the plane of body x. Half a turn reaches every direction, because the tilt goes to both sides. When the servo
  does not turn all of it, `mount.range` says which directions are left.
- A polar mount has to turn before it can push the other way, so it steers later than an X/Y mount. The page says so
  where the mount is chosen and in Preflight, calmly: "Fly it in Ember Studio first".
- What the board assumes until somebody calibrates it: X/Y 90°, 6 servo degrees for one of the nozzle, limits 30° to 150°. Polar as
  measured on the real mount: rotation 90°, 1 to 1, 0° to 180°; tilt 90°, 4.5 to 1, limits 67° to 113°, because its arm touches the
  body tube at about 5.7° of tilt. The nozzle may go 5° with both.
- The nozzle follows with at most 200° per second in x and y. A polar mount turns with at most 400° and tilts with at most 130° per second.
- The board only knows that it keeps numbers, not that somebody has measured them. Numbers equal to those it starts with count as
  calibrated only when they were saved as measured from this computer (`servo_measured.json`).
- With firmware of protocol 1 there is only X/Y, the calibration is in the source, and limits are kept on this computer.

## Every element of the old window, and what replaces it

| Old | Trouble | New |
| --- | --- | --- |
| Mode switch SERIAL / SIM / REPLAY | The three look the same once connected | One connection menu: boards first, then the simulated board and recordings; simulated and replayed data has a colored band on every page |
| Port list, Rescan, baud rate | Bluetooth ports among them; the baud rate has no effect on USB | The list renews itself, Teensy boards come first and are named; baud rate only for ports that are not a Teensy; reconnects by itself |
| Dot, "LINK UP", "50 fps · crc 0" | Jargon | One word (Live, Stale, Lost) with the age of the last frame; details in the connection menu |
| ERROR as a state | No word about the reason | The station asks the board by itself; the reason and what to do are in the strip on every page, in Preflight and next to the phase |
| State label, ARMED chip | Stays lit after the link is gone | Flight timeline with the time in each phase, on the Flight page, and the phase in the top bar of every page |
| Altitude, Max, Vz, Batt | Vz once a second; 0 V in red on USB | Large altitude, climb rate worked out from 50 altitudes a second, highest point; battery as a level with volts, "USB only" without battery |
| (missing) SD, sensors, logging, parachute | Never shown | Status lamps with words, and alerts |
| Roll / pitch / yaw chart | Names of an aeroplane; jumps at 90° | A level: tilt from vertical and the side the nose leans to; tilt chart |
| 3D rocket | Exhaust drawn to the wrong side | Studio's rocket and scene, right signs |
| Round gimbal scope | The real limit is a square, corners could not be reached | Square pad: end of the nozzle, command and lean together |
| Charts with Pause and a window in seconds | Pause threw data away | Follow or hold; 10 s, 30 s, 1 min, 5 min, all; drag to zoom; nothing is lost |
| Ping button and "ms" | Work for the operator | Measured every 2 s by the station, shown with the link |
| Request status | Same | Gone; arrives once a second anyway |
| Telemetry rate slider | Did nothing on USB | Choice of five rates under Link, only for the radio |
| ARM button | Enabled when the firmware would refuse; Enter pressed Cancel | Shows what is not ready, asks for the word, Enter arms; result comes from telemetry |
| DISARM button | One among many | In the top bar of every page from ARMED on, shortcut `mod+.` |
| "CMD_ARM: OK" label | One line, next message hides it | Result where the button is, and an event log |
| Servo test: list, slider, Send | No exact angle; the parachute servo started at 90° and moved with one click | One card per servo: typed angle, steps of 0.1°, 1° and 5°, arrow keys, named positions; limits that can be set to where the servo stands; the parachute is locked until DEPLOY is typed |
| Jog sliders X and Y | Same | Exact fields for the nozzle angle, the pad for dragging, Center |
| (missing) calibration | Constants in the firmware | Guided calibration for both mounts, saved on the board |
| (missing) kind of mount | Only X/Y | Chosen on the Servos page, saved on the board |
| Zero altitude | Nothing said it also calibrates the gyro | "Set zero here", says what it does, that it takes 2 s of stillness, and shows whether the rocket is still |
| Record button and file dialog | Forgotten, flight lost | Always on; the top bar shows it |
| PID: axis switch and three fields | X numbers could be written to Y, zeros before Read | Both axes side by side, board value next to the edit, changes marked, one Write that reads back; sets saved on the computer |
| Self test table | Detail cut to 72 px; PASS for tests nobody checked | Cards by subsystem with the whole answer and what to do on failure; for servo, buzzer and light the operator says whether it worked |
| Deploy cycle in Self test and in Commands | Twice | Once, with the parachute servo |
| SD log list, Download, Save | Corrupt above 1.4 MB; no way to look at a log | Part of Flights: one press downloads, checks and opens the flight |
| Replay | From the start, no seeking | Flights: charts, 3D and playback as in Studio |
| Packet inspector | 5 s of frames, hex only | Link page: decoded frames, filter by type, commands and answers kept separately |

## Checks, refusals and overrides

- A **refusal** (`core/rules.py`) keeps a command from being sent. Almost all of them are what the firmware refuses anyway.
- A **check** (`core/checks.py`) is advice. Whatever is not in order is shown again before ARM is typed.
- An **override** takes one check, or one item of the operator's own list, off the count. It is set for each one, or for all that are
  left after they have been shown. It hides nothing: what is overridden stays on the Preflight page with what is wrong, is counted in
  the top bar and on the Flight page, is listed before arming, and is in the event log.
- An override covers only the problem that it was set for. When it gets worse or becomes another one, the check counts again. All
  overrides end with the connection.
- Of the refusals only that of a parachute servo that is not stowed is the station's own; it gives way to an override, and the
  firmware stows the servo when it is armed. A sensor that does not answer cannot be overridden: the board refuses to arm, and without
  it the parachute would stay in.
- A battery of which the board reads no voltage is not the same as none: when the servos have their 6 V, there is one.

## Pages

- **Flight** `#/flight` (home): what matters while something is about to fly or is flying.
- **Preflight** `#/preflight`: checks from telemetry, self tests, the operator's own list, then ARM.
- **Servos** `#/servos`: exact control, calibration, steering check, parachute.
- **Gains** `#/gains`: controller gains of both axes.
- **Flights** `#/flights`: recordings and SD logs; `#/flights/<id>` shows one.
- **Link** `#/link`: events, frames, errors, radio rate.
- **Assistant**: a drawer on the right, on every page.
