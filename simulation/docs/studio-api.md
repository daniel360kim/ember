# Studio API

The contract between `ember_sim.studio` (FastAPI) and `web/` (React). Everything is under
`/api`. JSON unless marked *binary*. SI units everywhere; the browser converts for display
using the units in the schemas.

Errors use normal HTTP codes with `{"detail": "...", "errors": [{"path": "stages.0.body.1.length", "message": "..."}]}`.
`errors` is present for validation failures (422) and `path` matches the submitted document.

## Binary container (EMB1)

Meshes, flights, gym snapshots and flow fields travel as one self-describing blob
(`application/x-ember`):

```
bytes 0-3   ASCII "EMB1"
bytes 4-7   uint32 little-endian, length H of the header
next H      UTF-8 JSON header, padded with spaces so the payload starts 8-byte aligned
rest        raw little-endian arrays
```

The header is free-form JSON plus `"arrays": {name: {"dtype": "f4|f8|i4|u4|u1", "shape": [..], "offset": bytes from payload start}}`.
Offsets are 8-byte aligned.

| Content | Header | Arrays |
| --- | --- | --- |
| Flight | `events, summary, parameters, warnings, channels` (everything recorded) | `time` (f8), one f4 array per requested channel; unknown names are left out |
| Ensemble | `flights`, the numbers of the saved flights | `time` (f8), one f4 array `[flight][time]` or `[flight][time][component]` per channel, NaN after a flight has ended |
| Snapshot | the snapshot's `meta` | the field names of `runs.Snapshot`, `c_<channel>` |
| Policy | size, cost and gains | `time`, `tilt`, `rate`, `command`, `pid` |
| Flow solution | coefficients, `ca_parts`, `info`, `slices: [{name, origin, du, dv, fields, stride}]` | `mesh_v`, `mesh_f`, `cp`, `s<i>_<field>`, `h_<history>` |
| Meshes | `components` | `v<i>` (f4), `f<i>` (u4) |

Unknown coefficients (the panel method has no drag) are `null`.

## Meta

| Method, path | Returns |
| --- | --- |
| `GET /api/meta` | version, torch version, devices, workspace and runs folder, tool availability `{cad, gmsh, su2, compiler, onnx, gymnasium}` |
| `GET /api/schemas` | `{name: JSON Schema}` for vehicle, mission, training, aero, evaluate, tune, calibrate, optimize; includes the defaults of nested objects |
| `GET /api/channels` | `sim.result.CHANNELS` as JSON |
| `GET /api/parameters` | `core.param_defs.PARAMS` as JSON; the usual spreads of a certain vehicle are in its analysis |
| `GET /api/materials` | materials and finishes |

## Vehicles

A vehicle id is the file stem in `<workspace>/configs/vehicles`.

| Method, path | Body | Returns |
| --- | --- | --- |
| `GET /api/vehicles` | | `[{id, name, description, modified, length, diameter, mass}]`, with `error` for files that cannot be read |
| `GET /api/vehicles/{id}` | | `{id, spec}` |
| `PUT /api/vehicles/{id}` | `{spec}` | saves, `{id, spec}` |
| `POST /api/vehicles` | `{spec, id?}` | creates with a free id |
| `DELETE /api/vehicles/{id}` | | moves the file to `<workspace>/.trash` |
| `POST /api/vehicles/import/expect` | | 204. Somebody is choosing a file: the server loads what it takes to read a CAD model |
| `POST /api/vehicles/import` | multipart `file` (.yaml, .ork, .step, .stl, ...), `configuration?` of an OpenRocket design | `{spec, warnings, report}` (not saved); `report` is what the reader noted, for a CAD file as `/cad` returns it |
| `POST /api/vehicles/export` | `{spec, format: "yaml"\|"step"\|"stl"\|"ork"}` | file; the header `X-Ember-Notes` holds a percent-encoded JSON list of what the format cannot represent |
| `POST /api/vehicles/analyze` | `{spec}` | `Analysis`, fast enough to call while typing |
| `POST /api/vehicles/mesh` | `{spec}` | *binary*: header `{components: [{name, type, internal, color, opacity}]}`, arrays `v0,f0,v1,f1,...` |
| `POST /api/vehicles/cad` | `{spec, stage}` | how the CAD model of a stage was understood: `{findings: [{topic, text, confidence}], parts: [{name, inside, mass, cg, material, volume, external, color}], transform, warnings}` |
| `POST /api/vehicles/aero` | `{spec, machs, alphas_deg, altitude, power_on, database?}` | `{mach, alpha_deg, series: {ca, cn, cm, cp, cn_alpha, ca_friction, ca_pressure, ca_base}, air: {density, pressure, temperature, sound_speed, viscosity}, warnings}`, each series `[mach][alpha]`, `air` the standard atmosphere at the altitude; `database` is a file name in `configs/aero` or the id of an aero run, in place of the one the vehicle names |

`Analysis = {length, diameter, ref_area, mass: {total, dry, propellant}, cg: {loaded, empty}, cp, stability: {loaded, empty, doubt}, inertia: {loaded, empty}, thrust_to_weight, motors: [{mount, name, count, impulse, average_thrust, burn_time, class, diameter, length, mass}], items: [{name, kind, mass, cg, computed}], stations: {name: [aft, fore]}, steering, spreads: {name: [low, high]}, geometry, aero_database, warnings: [..]}`

`computed` is the mass of a weighed component by its size and material, else null. `steering` is null without a
gimbal, else what the gimbal has to overcome (`studio/steering.py` has the theory): `{mount, pivot, speed, aero, gimbal,
reach_deg, top_speed, balance_speed, min_gain, max_incidence_deg, growth_rate}`. `aero` and `gimbal` are the moments about the
CG in N m per degree, of angle of attack and of deflection, at each airspeed in `speed`; `aero` is positive when it
turns the rocket over. `min_gain` is the smallest proportional gain that holds it up to `top_speed`, the end of the burn.

`spreads` are the usual limits of every episode parameter for this vehicle. They are what varies in a mission, a comparison, a
search of gains or a training whose `dispersions` or `randomization` are null.

`geometry` is a fingerprint of the external shape. Whatever was computed for the same shape carries the same one.
`aero_database` is null when the vehicle names no database, else `{file, problem}`. With a `problem` (another shape, no
such file) the flight model leaves the database out.

## Missions

A mission is one flight or a Monte Carlo batch, ready to be started as a run of kind `flight`. Its id is the file stem
in `<workspace>/configs/missions`.

| Method, path | Body | Returns |
| --- | --- | --- |
| `GET /api/missions` | | `[{id, name, description, modified, vehicle, flights}]`, with `error` for files that cannot be read |
| `GET /api/missions/{id}` | | `{id, spec}` |
| `PUT /api/missions/{id}` | `{spec}` | saves, `{id, spec}` |
| `POST /api/missions` | `{spec, id?}` | creates with a free id |
| `DELETE /api/missions/{id}` | | moves the file to `<workspace>/.trash` |

`description` is the comment at the top of the file, which survives saving. `vehicle` is the id of the vehicle it was
made for, null when the file defines one of its own. Names of other files in `spec` are absolute as far as they exist.

## Trainings

A training is the task, the algorithm, the network and the budget of a policy, ready to be started as a run of kind `train`.
Its id is the file stem in `<workspace>/configs/training`.

| Method, path | Body | Returns |
| --- | --- | --- |
| `GET /api/trainings` | | `[{id, name, description, modified, vehicle, algorithm, task}]`, with `error` for files that cannot be read |
| `GET`, `PUT`, `DELETE /api/trainings/{id}`, `POST /api/trainings` | as for missions | as for missions |
| `POST /api/trainings/check` | `{spec}`, vehicle inline | builds everything the training needs without flying, in about a second: `{inputs, sizes, weights, period, cost, obstacle, episode: {steps, seconds}}`. Settings that do not go together are refused with 422, like invalid values |
| `GET /api/algorithms` | | `{algorithm: [{id, vehicle, task}]}`, the training runs of this workspace by the algorithm they used, newest first |

`inputs` names every number the network sees, `sizes` are the widths of its layers from the inputs to the outputs. `cost` is what
an export would report (see Deployment), `obstacle` why the flight computer could not run the policy, else null.

## Aerodynamics

| Method, path | Returns |
| --- | --- |
| `GET /api/aero/runs` | what every aero run was asked for and has found so far: `[{id, vehicle, geometry, ref_diameter, solver, machs, alphas_deg, phis_deg, altitude, solutions, failures, samples, database}]`, with `error` for runs that cannot be read |
| `GET /api/aero/databases` | the files in `<workspace>/configs/aero`: `[{id, file, modified, geometry, ref_diameter, description, samples}]`, with `error` for files that cannot be read |
| `POST /api/aero/databases` | body `{run}`; copies the database of a run to `configs/aero/<run id>.json` and returns its entry. The vehicle outlives the run that way |

A sample is `{mach, alpha, phi, ca, cn, cm, cy, cl, cn_alpha, cp, reynolds, altitude, power_on, source, viscous}` with
angles in rad, the convention of `aero/database.py` and null for what the source does not know. `viscous` is false for
sources without friction and separation: the flight model adds these to such samples, so it does not pass through them.
`solutions` are the samples of `artifacts/flow/<n>.npz` with `n`, `converged` and `warnings`; they appear while the solver
works. `failures` are the conditions it could not solve, `{mach, alpha, phi, error}`. `samples` is what the flight model would
use, and `database` whether there is a file it can use. To fly with a database, a vehicle names its `file` in `aero.database`.

## Motors and weather

| Method, path | Returns |
| --- | --- |
| `GET /api/motors?q=&diameter=` | bundled and workspace motors `[{id, name, manufacturer, class, diameter, length, impulse, average_thrust, burn_time, total_mass, propellant_mass}]` |
| `GET /api/motors/{id}` | one motor with `time`, `thrust`, `mass` arrays |
| `POST /api/motors/import` | multipart .eng/.rse/.csv, saved to `<workspace>/configs/motors` |
| `POST /api/motors/resolve` | body `{motor}`, anything a mount can hold (name, file, thrust curve, grain design); that motor with its arrays |
| `POST /api/motors/simulate` | body `GrainMotor`; motor with its arrays, `pressure`, `kn`, `burned_depth` histories, `sections: [{diameter, depth}]` per grain, `specific_impulse`, `port_to_throat`, `expansion_ratio`, `volume_loading` |
| `GET /api/motors/online?q=`, `POST /api/motors/online/{id}` | ThrustCurve search and download |
| `POST /api/environment/profile` | body `{environment}`; `{altitude, temperature, pressure, density, sound_speed, wind_east, wind_north, sigma}` |
| `POST /api/environment/weather` | body `{latitude, longitude, time}`; an `Atmosphere` spec from Open-Meteo |
| `POST /api/environment/sounding` | multipart NetCDF, CSV or Wyoming text; an `Atmosphere` spec |

The header `X-Ember-Notes` of the last two holds a percent-encoded JSON list of what was assumed to fill gaps in the
data.

`depth[i][j]` of a section is the distance (m) from the port to the point `x_j, y_i` of a square around the grain, so
the propellant left at a burned depth `b` is where `depth > b` inside the diameter. It is null for an end burner.

## Runs

Every long computation is a run (see `runs.py`).

| Method, path | Returns |
| --- | --- |
| `GET /api/runs?kind=` | run infos, newest first: what is in their `run.json`. `vehicle` is the name of the vehicle, which older runs do not say |
| `POST /api/runs` | body `{kind, config}`; validates, creates, starts it in a process of its own. The stored configuration holds the vehicle inline and absolute file paths |
| `GET /api/runs/{id}` | `{info, config, checkpoints, snapshots, artifacts}` |
| `PATCH /api/runs/{id}` | body `{name}` |
| `DELETE /api/runs/{id}` | only finished runs |
| `POST /api/runs/{id}/stop` | asks the job to finish cleanly; a second call kills it, or answers 409 if the Studio did not start it |
| `GET /api/runs/{id}/metrics?since=n` | `{rows, next}` |
| `GET /api/runs/{id}/log?since=n` | `{rows, next}` |
| `GET /api/runs/{id}/flights` | `{flights: [summary, ...], statistics, saved}`; grows while a batch is flown. `sim/statistics.py` describes the statistics. `saved` are the numbers of the flights that have a time history |
| `GET /api/runs/{id}/flights/{n}?channels=` | *binary*: header `{events, summary, parameters, warnings, channels}`, arrays `time` and one per channel |
| `GET /api/runs/{id}/ensemble?channels=&points=&end=` | *binary*: these channels of all saved flights at `points` common instants (200) from 0 to `end` seconds, by default the longest flight |
| `GET /api/runs/{id}/snapshots/{iteration}` | *binary*: `Snapshot`, meta in the header |
| `GET /api/runs/{id}/policy?checkpoint=` | *binary*: a checkpoint of a training, `best.pt` by default: its size and what it does, see below |
| `POST /api/runs/{id}/resume` | goes on with a training that was stopped or has failed, from its last checkpoint; 409 without one |
| `GET /api/runs/{id}/flow`, `/flow/{n}` | flow solutions: list, then *binary* `FlowSolution` |
| `GET /api/runs/{id}/artifacts/{path}` | file |

The `summary` in the info of a run of one flight holds its outcome and its headline numbers. That of a batch holds `spread: {number:
{p50, p5, p95, mean, std}}`, where the median `p50` stands for the batch and nine out of ten flights lie from `p5` to `p95`, and the same
as for one flight in `nominal`, for the nominal one.

`events` are `{name, time, altitude, speed, detail}`, in order of time. Most say what happened to the rocket: `ignition`,
`liftoff`, `rail_exit`, `burnout`, `max_speed`, `max_q`, `separation`, `apogee`, `deploy`, `landing`, `lost_control`, `no_liftoff`,
`timeout`, `failed`. With the controller `firmware` there are two more, which say what the flight computer believed and did:
`flight_computer`, with the state it enters as the `detail`, and `release`, its order to open the recovery devices. Of the
numbers in `summary`, `deployment_delay` counts from the apogee to the first `deploy` and is negative if that came first.

`/policy` answers with the header `{checkpoint, iteration, env_steps, minutes, inputs, sizes, weights, period, cost, obstacle, gimbal_limit,
burn_time, gains, centre, pid_gains}` and the arrays `time` (s since ignition, five moments of the burn), `tilt` (rad), `rate` (rad/s),
`command` `[moment][axis][rate][tilt]`, the nozzle angle in rad against a tilt toward body x and toward body y, and `pid`
`[rate][tilt]`, the same for the PID of the flight computer. `gains` are Kp and Kd of the PD controller that comes closest to it near
upright, `[moment][axis][per tilt, per rate]`, and `centre` `[moment][axis]` is the tilt in rad at which it leaves the nozzle centred,
null if it always deflects it.

## Previews

| Method, path | Returns |
| --- | --- |
| `POST /api/preview` | body: a mission, like the `config` of a run; *binary*: its nominal flight, in the format of the flights of a run |

What a flight would be while somebody is still at its settings. No run is made and nothing is written. `flights` is
ignored. Of the `dispersions` only those of the kind `fixed` count, which correct every flight, and the `nominal`
values that others vary around; what a calibration has found comes as one or the other. The numbers in `summary` are
to the last digit those of a run of one flight. (In a batch the noise of the sensors is drawn for all flights together,
so the nominal one there differs by as much as noise does.)
Where a run could record more than 600 000 samples, `t_max` times `output_rate`, a preview takes fewer.
The arrays are thinned to what a drawing needs: `time`, `position`, `speed` and `tilt` at up to a thousand instants and at
every event.

The server computes one preview at a time, on one core. It keeps the last vehicles it has compiled, so another wind,
launch or gain costs little more than the flight itself, and it keeps the last answers. Files that a vehicle refers to
are looked at every time. A client whose settings have changed meanwhile closes the connection (in a browser, by
aborting the request), and its flight is dropped. A flight that takes more than ten seconds of processor time is given
up with 503. The first preview of a new kind of vehicle has to wait until its native code is built.

The server flies previews with the code it was started with, while a run always has the code on the disk. After an edit
of the simulator, start the Studio again to see it in previews, too.

Whoever asks for previews is about to fly: the server then keeps a process ready, in which the next run starts at once.

## Control

| Method, path | Returns |
| --- | --- |
| `POST /api/control/analyze` | body `{vehicle, controller, estimator?, environment?, time?}`; how stable the loop is all along the burn, and everything about one instant of it, see below |
| `POST /api/control/gains` | the same body; `{time, gains: {kp, ki, kd, ...}}` over the burn for a PID and an LQR, empty for the others |
| `POST /api/control/try` | body `MissionSpec` with one flight; *binary*: the flight as from a run, but at once and without leaving one. About a second for a vehicle that has flown before, some ten times that with MPPI |
| `GET /api/controllers` | `[{id, name, description, modified, vehicle, controller, estimator}]`, with `error` for files that cannot be read |
| `GET`, `PUT`, `DELETE /api/controllers/{id}`, `POST /api/controllers` | as for missions |

A saved controller is a `SavedController` in `<workspace>/configs/controllers`: a controller and the attitude filter it was tuned
with. `vehicle` is the id of the vehicle it was tuned for, or null. A vehicle that has no file yet is left out when it is saved.

```
analysis = {
  time, stable,                                                     s, the instant in detail: the one asked for rounded to one of the sweep, by default the worst one
  worst, growth,                                                    s, that worst one; by how much a tilt grows during all unstable times together
  sweep: {time, steers, stable, gain_margin_db, gain_reduction_db, phase_margin_deg, crossover, delay_margin, disc_margin,
          growth_rate, least_gain, most_gain},                      each a list over 33 instants from liftoff to burnout
  burn: {time, thrust, speed, altitude, authority, tipping},        lists over the same instants: the nominal climb, and what nozzle and air do to the rocket
  open_loop_poles, closed_loop_poles,                               [[real, imaginary]], rad/s
  frequency, gain_db, phase_deg,                                    of the open loop; the last two [[about x, about y]]
  step_time, step_tilt, step_nozzle,                                after a jump of the wanted attitude, per unit of it, [[about x, about y]]
  phase: {frequency, margin, controller, servo, delay, sampling, airframe}
}
```

`ember_sim/control/analysis.py` and `limits.py` describe the numbers. A margin is null in an unstable loop and where nothing limits it.
`steers` is false while the controller gives no commands, like the firmware before it has noticed the launch; that does not count
for `worst`. `least_gain` and `most_gain` are the factors on all gains between which the loop is stable, or for an unstable loop
those of the nearest stable range, null if there is none. `phase` says in degrees who adds to the phase margin and who takes from
it, null if the loop gain never is one. The first analysis of a vehicle takes about a second and other gains a tenth of one.
Both are kept, so that the page can ask while somebody drags a gain. Like everywhere, a policy is named by the id of its run or
by a file.

The jobs `tune` and `evaluate` write `artifacts/comparison.json`, which grows while an evaluation is under way, and `tune` also
`artifacts/controller.yaml`; `ember_sim/control/evaluate.py` and `tune.py` describe the contents. They compare how rockets are
steered, so parachutes open as the vehicle file says, whatever a contender of the type `firmware` would order.

## Deployment

| Method, path | Returns |
| --- | --- |
| `POST /api/deploy/export` | body `{run?, checkpoint?, target: "cpp"\|"onnx"\|"torchscript", class_name?}`; `{files: [{name, text or base64}], report}` |
| `GET /api/deploy/firmware` | whether the flight computer's own code can fly here: `{source, compiler, problem}`; `problem` is null if it can |
| `POST /api/deploy/check` | body `{vehicle, controller?}`, the controller of the type `firmware`; what the flight computer does on the nominal climb of that vehicle: `{launch: {time, weakest_thrust, problem}, answers: [{toward, lean_deg, x_deg, y_deg, turn}], linkage: {file, line, old, new} or null}`, the last being the line of the firmware that would make up for what the vehicle file says about the linkage |
| `POST /api/deploy/rehearsal` | body `{mission, flight?}` or `{run, flight?}`; *binary*: that flight with the flight computer in charge, as from a run, and watched until some seconds after the touchdown |

`checkpoint` is a file name among the checkpoints of `run`, by default the best one, or without a run a `.pt` file in the
workspace. An export takes some seconds, because the result flies next to the original first:

```
report = {
  target, policy: {policy, run, checkpoint, vehicle, network, observes, commands, guidance},     texts for people
  rate,                                                                                          Hz
  parity: {flights: {states, sequences, largest_deg, rms_deg, command_deg}, random: {...}},      against PyTorch: readings, and the flights they are from
  tolerance_deg,
  cost: {flash, ram, operations, time, load, rule},                                              C++ only: bytes, bytes, per run, s per run, share of the processor
  launch: {time, weakest_thrust},                                                                C++ only: when the firmware notices the launch, and the share of the thrust it needs
  install: {folder, main, edits: [{line, old, new}], existing},                                  C++ only: where the files go, what to change in main.cpp, which of them are there already
  interface: {period, gimbal_limit, inputs, initial_memory, ...},                                ONNX and TorchScript only; also in the metadata of the file
  notes: ["..."]                                                                                 what to look out for, most important first
}
```

`parity` is null without a compiler, and has no `flights` for a policy of unknown origin. `launch` is null in both cases, and
while the firmware does not compile. Lines of `main.cpp` count from 1, `old` is null for a new one, which goes below that line, and
`edits` is null when nobody can tell any more. A policy that needs what the flight computer cannot measure is refused with 422, and
an export that computes something else than PyTorch with 500.

The controller `firmware` takes the `policy` to put on board, by run id or file, and flies it as the C++ code that an export
writes, in missions and batches as well as here. In a check, `launch.time` is null if the launch is not noticed, and `weakest_thrust`, the
share of the nominal thrust that is needed, goes from 0.5 (or less) to 1.5 and is null if that is not enough. `answers` say for a
lean toward `+x`, `-x`, `+y` and `-y` of the body where the firmware sends the nozzle, in its own signs, and what this adds to the
lean, in rad/s^2: negative brings the rocket back.

A rehearsal needs a controller of the type `firmware` or `policy`. Its header also has `problems`, sentences for a flier, and
`moments: [{state, time, altitude, speed}]`, the states that the flight computer enters (ARMED, BOOST, COAST, APOGEE, DESCENT,
LANDED). It takes some seconds, for a new kind of vehicle up to half a minute.

## Flight logs

They lie in `<workspace>/configs/logs`: tables of any altimeter and recordings of the Ember rocket. The id of a log is its file name.

| Method, path | Returns |
| --- | --- |
| `GET /api/logs` | `[{id, path, modified, size, simulated}]` |
| `POST /api/logs` | multipart file; 201 with the reading, or 422 if there is no way to read it. An upload never replaces another log |
| `POST /api/logs/{id}` | body `{columns?, scales?, time_offset?}` as in a `CalibrationSpec`; the reading with these corrections |
| `POST /api/logs/example` | body `{vehicle, environment?, launch?}`; flies that vehicle with a known difference, keeps what its instruments would have recorded, and returns the reading. Takes some seconds, for a new kind of vehicle up to half a minute |
| `DELETE /api/logs/{id}` | moves the file to `.trash` |

```
reading = {
  id, path,                                                     path: relative to the workspace, as `log` of a calibration takes it
  columns, preview,                                             titles, and the first rows as they are in the file; no preview for a recording
  guesses, scales,                                              what the columns probably are, {quantity: column} and {quantity: factor to SI}
  signals: {quantity: {label, unit, display_unit, display_scale, group, source, rate, noise, time, value}},
  liftoff: {time, uncertainty, method}, apogee,                 on the clock of the log, like the times of the signals
  notes, problem,                                               what was assumed, [{key, text}]; and {key, text}, why it cannot be calibrated with yet, null if it can
  quantities: {name: {label, unit, group}},                     what a column can be
  simulated: {vehicle, parameters}                              of an example: the episode parameters that a calibration should find; null for real logs
}
```

Signals are thinned out for a plot, the way down more than the climb. With the `problem` `launch` nobody can tell from them when the
rocket left; they are there all the same, as the instruments show them, so that somebody can see it and say `time_offset`. With `columns`
the titles do not say what is what. The keys of notes and problems are there for programs, and stay when a text changes.

A job `calibrate` takes `path` as its `log`, and leaves `artifacts/calibration.json`; `Calibration.report` in
`ember_sim/sysid/calibrate.py` describes it. What it has found stands in `artifacts/vehicle.yaml`, as far as a vehicle file has a place
for it, and in full in `artifacts/dispersions.yaml` as corrections for flights of the vehicle as it was. Use one or the other, not both.

## Design studies

The job `optimize` renews `artifacts/designs.json` after every round of its search: every design that was tried with its metrics,
which one is the best, and what each limit costs. `Study.report` in `ember_sim/optimize/design.py` describes it. The best design is
in `artifacts/vehicle.yaml`, its flight and that of the vehicle as it was in `flights/1` and `flights/0`.

## Live updates

`GET /api/ws` (WebSocket). The client sends `{"subscribe": ["<run id>", ...]}` (replaces the
previous set); run list changes are always sent. The server pushes

```
{"type": "run", "info": {...}}                        any run whose run.json changed
{"type": "removed", "id": "..."}
{"type": "metrics", "id": "...", "rows": [...], "next": n}
{"type": "log", "id": "...", "rows": [...], "next": n}
{"type": "snapshot", "id": "...", "iteration": n}     fetch it if you want it
```

On connecting, the server sends every unfinished run and every run changed in the last ten
seconds. After a subscription it sends empty metrics and log batches whose `next` is the
current position (fetch earlier rows by REST) and the newest snapshot. Rows always arrive
before the news that their run ended. It follows the files, so runs started from a terminal
appear too.

## Safety

The server binds to 127.0.0.1 unless told otherwise; listening elsewhere needs `--host` and
then a random access token. It accepts only loopback names in `Host` and only its own address
in `Origin`, so a web page you happen to visit cannot drive it.
File names from clients are never used as paths without validation, uploads have a size
limit, and archives are read without extracting them to disk.

Files may come from anywhere. What a small one could blow up to, by references or by compression, is
limited, and a file for which there is no memory or that is nested too deeply is refused with 422. A CAD
file can also crash the geometry kernel, which a single wrong reference in a STEP file is enough for. So
CAD files are read in a process of their own (`studio/cad_reader.py`), whether they are imported or belong
to a vehicle. It is ended after four minutes, or when it takes more than 8 GB of memory or half of what the
computer has, and the answer is a 422 that says so.
