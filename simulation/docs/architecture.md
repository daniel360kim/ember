# Architecture

Ember is a differentiable rocket simulator with a flight-control training stack and an
application (Ember Studio) on top. This page is the map: conventions, layers, and the
contracts between modules. Read it before changing anything that crosses a module boundary.

## Conventions

These hold everywhere. A sign error here is invisible until a rocket flies the wrong way, so
each has a test.

| Topic | Convention |
| --- | --- |
| Units | SI. Spec fields a person types in degrees end in `_deg`. |
| World frame `_w` | ENU at the launch site: x east, y north, z up. |
| Body frame `_b` | Origin on the centreline at the **aft end** of the assembled vehicle, **+z toward the nose**. "Station" means body z. |
| Quaternion | Scalar-last `[x, y, z, w]`, rotates body to world. The firmware is scalar-first; convert only in `deploy`. |
| Angular rate | Body frame, rad/s. |
| Position | Of the *instantaneous* centre of mass. |
| Velocity | Momentum over mass: the velocity of the airframe, but for the gas on its way to the nozzle (1 mm/s for an F motor, 2 cm/s for an M). The centre of mass also drifts through the airframe while a motor burns. |
| Gimbal deflection `(dx, dy)` | Tilts the thrust toward body +x, +y. So `+dx` torques about **-y** and `+dy` about **+x**. The firmware's `x_deg` has the opposite sign of `dx`; convert only in `deploy`. |
| Compass angles | Degrees clockwise from north. Wind is given by the direction it blows *from*. |
| Batch | First dimension always, scalars per row are `(B, 1)`. |
| Aerodynamic coefficients | See the docstring of `aero/database.py`. |

Torch code is out-of-place (safe to backpropagate through), makes no assumption about dtype or
device (constants are `register_buffer`s in float64, cast by `.to()`), and avoids Python loops
over components: at batch size 1 the cost is the number of torch calls, not the arithmetic.
Builders that run once per vehicle are plain numpy in float64.

## Layers

```
 studio/  cli.py                         application: server, jobs, web GUI, command line
 learn/  control/  estimation/  sysid/   policies, algorithms, classical control, calibration
 sim/  sensors/                          closed loop, events, Monte Carlo, vectorized envs
 dynamics/                               equations of motion and actuators (torch)
 environment/ propulsion/ aero/          models the plant samples (torch), built from specs
 geometry/  cad/                         shape and mass from a parametric design or a CAD file (numpy)
 spec/  core/                            declarative schema; math, tables, shared types
```

Imports point downward only. `spec` imports neither torch nor a geometry kernel. Heavy or
optional packages (OpenCASCADE, gmsh, FastAPI, gymnasium, onnx) are imported inside the
functions that need them, with an error message naming the extra to install.

### Native code

`dynamics/compiled.py` runs the project's own torch code once on symbolic tensors, turns the
recorded operators into one C++ function and compiles it with the local compiler (cached per
user, checked against torch when loaded). There is still only one copy of the physics.

Flights go further. `sim/native.py` records the steps of the integrator, the event functions, the
control tick (sensors, estimator, guidance, controller, actuators) and the channels of a flight as
well. A driver in C++, `sim/native.cpp`, calls them and contains no equation itself. It flies every
rocket on a clock of its own, on as many threads as torch may use, until Python has to deal with
something: a motor lights, a canopy opens, the leg is over. The nominal flight of the Atlas takes
30 ms of processor time and one of a batch in gusts 7 ms, a thirtieth and an eighth of what it takes
if Python goes from step to step. `sim/adaptive.py` still does that where there is no native code:
without a compiler, on other devices, for gradients, and in the first seconds of a new kind of
vehicle. The tests use it as the reference, with which events agree to a microsecond.

Once its code is there, a flight is the same to the last bit, whatever the number of threads and
whoever else is in the batch. With `CompiledPlant(plant, background=False)` a simulator waits for it.

What this asks of physics and of controllers:

- numbers are floats or tensors on modules, never literals chosen by a branch;
- no Python branching on the state: use `torch.where`;
- a torch operator nobody has used before may need a line in `_RULES`; until then the plant
  runs eagerly and the warning names the operator;
- software that is not made of torch, like the firmware, is a C function without a state of its
  own and is called through `compiled.call_rows`.

A controller that cannot keep to that, because it searches for a plan like `mpc` and `mppi`, flies as
well: its ticks stay in Python, only the steps between them are native. Its simulator knows why, in
`bodies[0].legs.ticks.failure`.

## From a file to a flight

1. `spec.VehicleSpec` validates YAML. Its JSON Schema also generates the Studio's forms, so
   units and descriptions live on the fields.
2. `geometry.build_geometry` (parametric) or `cad.cad_geometry` (STEP, STL, ...) produces a
   `VehicleGeometry` for aerodynamics and `MassItem`s for mass. Downstream code cannot tell
   which one it came from.
3. `propulsion.MotorBank`, `aero.build_aero` and `environment.build_environment` compile
   torch models that satisfy the protocols in `dynamics/interfaces.py`.
4. `dynamics.Plant` evaluates `x_dot = f(t, x, u, ctx)`. The derivation of the
   variable-mass equations is in its module docstring.
5. `sim` closes the loop: sensors, estimator, controller, actuator delay, events, integration.

`EpisodeParams` (`core/params.py`) holds every quantity that may differ between two flights of
the same design as columns of one tensor. Domain randomization samples it, Monte Carlo
disperses it, system identification differentiates with respect to it. How far off each usually is
stands in one place, `sim.dispersion.usual_spreads`. It is what varies when nobody says more, and what a
calibration expects before it has seen the log. How well the side force is known depends on the shape of the rocket.
The first flight of a batch is the nominal one. It has the values that a mission fixes for all flights, and those
around which it lets the others vary (`DispersionSpec.corrections`).

What a flight has shown to be true of a rocket belongs into its file: `aero.drag_factor`, and `zero_deg` and `travel`
of a gimbal. The parameters of a flight come on top of them. Factors are multiplied, everything else is added.

## From a click to a picture

Every long computation is a run: a directory (`runs.py`) and a process that works on it
(`jobs.py`). The Studio only looks at the files, so runs started in a terminal appear in the
browser as well. Loading torch takes a process longer than flying takes the rocket, so nothing
that somebody waits for should start with it:

- `studio/spare.py` keeps one process ahead that has loaded everything, flown a rehearsal and
  waits to be told its run. Whatever a flight loads late or works out once per process belongs
  into `sim.mission.prepare`. A process is only used if neither the code nor the environment
  has changed since it was started. It is for flights and has one core (`studio/threads.py`);
  batches and other heavy jobs start a process of their own with all of them. Its successor is
  started when the flight is on screen, because loading torch would compete with both.
- `studio/preview.py` flies the nominal flight in the server while the settings change.
  `studio/simulators.py` keeps the compiled vehicles for it and for the trial flights of the
  Control page, which take turns. What a new model of the plant needs to know about the vehicle
  must therefore come from its specification or from the files that it names. An edit of the
  Python code flies in the next run, but in previews only after a restart of the Studio.
- `studio/live.py` looks at young runs 25 times a second.
- `studio/cad_reader.py` keeps a process for CAD files, which can crash or fill the one that reads them. It
  starts when somebody opens the import dialog, because it takes a second to load the geometry kernel. The
  server puts it behind `geometry.build.read_cad`, so everything that builds a vehicle there goes through it;
  jobs and commands read such files themselves.
- `loading.py` goes around the first import of torch in every program. It keeps the garbage
  collector out of it, which would take as long again as a short flight.

## Module contracts

```python
# environment
build_environment(spec: EnvironmentSpec) -> EnvironmentModel
profile_table(environment, heights, ep=None) -> dict[str, ndarray]      # for plots
weather.from_netcdf / from_csv / from_wyoming / from_open_meteo         # -> atmosphere plus provenance

# propulsion
resolve_motor(ref: MotorRef, base_dir: Path | None = None) -> MotorData  # EMBER_MOTOR_PATH adds folders
MotorBank(mounts: Sequence[tuple[MotorMount, MotorData]], stage_offsets: Sequence[float]) -> PropulsionModel  # one offset per mount

# geometry
build_geometry(stages: Sequence[Stage], *, base_dir: Path | None = None) -> BuiltGeometry
skin_mesh(g: VehicleGeometry, *, n_theta: int = 48) -> TriMesh          # watertight exterior
component_meshes(stages, built: BuiltGeometry) -> dict[str, TriMesh]    # for display, internals too

# cad
cad_geometry(model: CadModel, *, base_dir: Path | None = None) -> CadResult

# aero
build_aero(g: VehicleGeometry, options: AeroOptions = ..., database: AeroDatabase | None = None) -> AeroModel
static_coefficients(aero, mach, alpha, *, phi=0.0, altitude=0.0, exhaust_area=0.0) -> dict[str, ndarray]
centre_doubt(g: VehicleGeometry) -> float     # calibres by which the centre of pressure, and so the static margin, may be off
side_force_doubt(g: VehicleGeometry) -> float # the same for the force at right angles to the body, as a fraction
panel_database(g, machs, alphas, ...) -> AeroDatabase                   # each solver also returns FlowSolutions
cfd.run_cfd(g: VehicleGeometry | TriMesh, case: CfdCase, ...) -> FlowSolution
cfd.cfd_database(g, cases, ...) -> AeroDatabase                         # leaves out what diverged or did not settle, and says so
su2_database(g, cases, ...) -> AeroDatabase

# sim
compile_vehicle(spec, environment=None, launch=None, ...) -> Vehicle    # one Configuration per set of attached stages
relocate(vehicle, environment=None, launch=None, ...) -> Vehicle        # the same in other air or on another rail, sharing all else
usual_spreads(geometry) -> dict[str, tuple[float, float]]               # limits of every episode parameter for a rocket of this shape
adaptive.integrate(f, t0, x0, ctx, *, t_end, events, stops, ...)        # every row has its own clock and events
FlightSimulator(vehicle, settings, launch, loop, rhs=CompiledPlant).fly(ep, seed=0, numbers=None, ...) -> list[Flight]
build_loop(vehicle, *, estimator, guidance, controller, dt=None) -> ClosedLoop

# control
build_controller(spec: ControllerSpec, vehicle, *, dt, base_dir=None) -> Controller
Controller.orders(memory) -> Orders                                     # what it decides besides steering; see below
build_guidance(spec: GuidanceSpec) -> Guidance
loop_analysis(vehicle, controller, estimator=None, time=None, ...) -> dict[str, ndarray]
evaluate.compare(EvaluationSpec, ...) -> Comparison                     # several controllers on the same flights, compared in pairs
tune.tune(TuneSpec, ...) -> Tuned                                       # by evolution or by gradient, checked on fresh flights

# learn
RocketVecEnv(spec: TrainingSpec, ...)                                   # reset, step, detach, set_difficulty, snapshot
save_policy(path, controller, ...) / load_policy(path or run id)        # checkpoint format ember.policy/1
train.train(spec: TrainingSpec, run: Run) -> summary                    # executing the directory of a stopped run goes on with it
algorithms.make_algorithm(spec, env, actor, *, iterations, generator) -> Algorithm      # bptt, shac, ppo, sac, es, imitation

# deploy
export_policy(source, target, *, vehicle, store, ...) -> Export         # C++ for the firmware, ONNX, TorchScript; checked against torch
FirmwareController.from_spec(FirmwareSpec, vehicle, dt=...)             # controller type "firmware", with its own PID or a policy on board
check_launch(vehicle, library) / check_steering(vehicle, computer)      # when it notices the launch, and which way it answers a lean
rehearse(mission, number=0, ...) -> Rehearsal                           # one flight, a policy on board if wanted, and what went wrong

# validation
load_dataset() -> list[FlightCase]                                      # 16 real flights, true heights
rocketpy_oracle.fly_case(case) / openrocket.simulate(path, ...)         # the same flight in other simulators
```

In `RocketVecEnv.step`, `reward + cost = alive * dt`, and reaching burnout is a truncation with
`success`, not a termination: bootstrap from `final_obs`. The environment and `PolicyController`
share one `PolicyInterface`, so a policy gives the same commands in training and in flight
analysis.

Gradients leave out the free play of the nozzle linkage by default, because an untrained policy
commands less than that and would learn nothing. For finding gains it points the wrong way, so
`control.tune` sets `ActuatorChain.exact_play`.

A controller may give orders: to open the recovery devices, which the firmware does, and to light the
motors with the ignition event `command`, which a landing policy does. An order names the instant from
which it counts. The flight simulator hears of it at the control tick at which it is given, and from
then on treats it as an event like liftoff or apogee (`sim.flight.Timeline`). With the controller
`firmware` the state machine takes the place of the apogee as a trigger, so an ordinary mission or
Monte Carlo batch shows what it does to the parachute; `opens_parachute: false` keeps the triggers of
the vehicle file. A flight computer is followed for as long as it may give orders: the firmware down to
the ground, which takes about three times the computing time of a flight that is steered until burnout.
What it believed is in the events `flight_computer` and `release` and in the channel `computer_state`,
next to what happened.

A landing policy flies in a mission as in training if the mission starts in mid-air (`launch: {mode: free,
height: 12, velocity: [0, 0, -9]}`), the mount of the landing motor has the ignition event `command` and
the parachute the trigger `never`.

The firmware in the loop is compiled from the repository's own sources, including the sensor and
control blocks cut out of `main.cpp`, so an edit there flies in the simulator without any copying.
If `main.cpp` changes beyond what `deploy/flight_computer.cpp` can stand in for, building it fails
with the reason. `FirmwareSpec.policy` puts a trained policy on board: the C++ that an export writes flies
in place of the PID. `firmware.activation` names the lines of `main.cpp` that this takes on the real
board, and the tests compile a firmware with exactly these changes and compare the two.

Sensors make noise only of the `noise` they are given, standard normal numbers or a generator to draw
them from; `None` means noise-free. In a simulated flight these numbers follow from the seed, the
number of the flight and that of the control tick (`sensors/noise.py`), so any flight of a batch can be
flown again alone: `FlightSimulator.fly(ep, seed=seed, numbers=[17])`. Filters
align on `SensorSuite.at_rest(...)`, never on a measurement taken under thrust.

The moving mass of a gimbal (`Gimbal.moving_mass`) must also be a part, or be inside the
measured airframe mass: the mass model takes it out of the airframe and lets it swing.

## Aerodynamic fidelity ladder

| Level | Module | Cost | What it is good for |
| --- | --- | --- | --- |
| 0 | `aero/` engineering model | instant | Drag build-up, distributed normal force, any angle of attack, rate damping |
| 1 | `aero/panel` | seconds | Subsonic normal force and centre of pressure of the actual shape |
| 2 | `aero/cfd` | minutes per condition | Flow up to Mach 5 around any closed shape, no meshing. Without friction at flight speed, so friction, base drag and separation from smooth sides still come from level 0 |
| 3 | `aero/su2` | minutes for a body flying straight, hours in three dimensions | RANS drag with an external, validated solver |

The flight model always evaluates level 0, because it supplies rate damping and covers every
flow angle. Higher levels are stored as an `AeroDatabase` and enter as a correction (database
minus level 0 at the same condition) that fades out away from the sampled conditions.
[flow-solvers.md](flow-solvers.md) says which solver to use when, and when a correction makes things
worse. `aero/run.py` is the job behind the Aero page and `ember aero`.
