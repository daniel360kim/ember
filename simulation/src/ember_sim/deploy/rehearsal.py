"""A flight in which the flight computer decides everything, the parachute included.

::

    r = rehearse(mission)
    r.moments       # ARMED at 0 s, BOOST at 0.46 s, COAST at 3.55 s, ...
    r.problems      # what a flier should know before trying this

``sim.flight`` lets a controller steer until the last motor is spent, and parachutes open there when the
vehicle file says so. The real parachute opens when the state machine of the firmware lets it go. To find
out what that means takes two flights. In the first one nothing opens, and the flight computer watches
it until it releases the parachute. In the second one the parachute opens at that instant. Up to there
the two are the same flight.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from ..core.math3d import cross, matvec, quat_to_matrix
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import MassState, PlantOutput
from ..dynamics.compiled import CompiledPlant
from ..dynamics.interfaces import NEVER
from ..sensors.noise import FlightNoise
from ..sim.assemble import build_loop
from ..sim.dispersion import sample_dispersions
from ..sim.flight import FlightSimulator
from ..sim.result import Flight
from ..sim.vehicle import compile_vehicle, find_vehicle
from ..spec.control import EstimatorSpec, FirmwareSpec, GuidanceSpec, PolicySpec
from ..spec.mission import MissionSpec
from ..spec.vehicle import RecoveryTrigger, VehicleSpec
from .export import export_policy
from .firmware import FirmwareController, check_launch

if TYPE_CHECKING:
    from ..runs import RunStore
    from ..sim.loop import ClosedLoop
    from ..sim.vehicle import Vehicle

_ON_THE_GROUND = 12.0       # s for which the flight computer is watched after touchdown. It takes 5 to be sure of it, and may start over once
_GENTLE = 15.0              # m/s, speed up to which a parachute may open
_LATE = 0.25                # s, difference between two events that is worth a remark


@dataclass(frozen=True)
class Moment:
    """The flight computer enters a state."""

    state: str                  # one of ``firmware.STATES``
    time: float                 # s since the ignition command
    altitude: float             # m, the true one
    speed: float                # m/s, the true one


@dataclass(frozen=True)
class Rehearsal:
    flight: Flight
    moments: list[Moment]
    problems: list[str]


def rehearse(mission: MissionSpec, *, number: int = 0, store: "RunStore | None" = None, base_dir: str | Path | None = None) -> Rehearsal:
    """Fly a mission with the flight computer in charge.

    Args:
        mission: with a controller that runs on the flight computer, its own PID ('firmware') or a
            trained 'policy', which is exported to C++ for this. Estimator and guidance do not count,
            because the firmware brings its own.
        number: which flight of a Monte Carlo batch; 0 is the nominal one. It has the rocket, the weather and the sensor
            noise of that flight.
        store: where run ids are looked up; the default run folder when omitted.
        base_dir: folder that file names in the mission start from.
    """
    design, folder = find_vehicle(mission.vehicle, base_dir)
    design = design.model_copy(deep=True)
    parachutes = _hand_over_parachutes(design)
    vehicle = compile_vehicle(design, mission.environment, mission.launch, physics=mission.simulation.physics, base_dir=folder)
    dt = 1.0 / design.avionics.control_rate
    computer = _flight_computer(mission, vehicle, dt, store, base_dir=Path(base_dir or "."), vehicle_dir=folder)
    loop = build_loop(vehicle, estimator=EstimatorSpec(type="mahony"), guidance=GuidanceSpec(), controller=computer, dt=dt)
    # One sample per control tick is what the flight computer sees when it watches the flight again.
    settings = mission.simulation.model_copy(update={"output_rate": 1.0 / dt, "stop": "landing", "dtype": "float64", "device": None})
    simulator = FlightSimulator(vehicle, settings, mission.launch, loop, rhs=CompiledPlant)
    ep = sample_dispersions(mission.dispersions, number + 1, mission.seed).index(slice(number, None))
    fly = lambda ep: simulator.fly(ep, seed=mission.seed, numbers=[number])[0]  # noqa: E731

    flight = fly(ep.replace(deploy_delay=NEVER))
    watch = _Watch(loop, vehicle, ep, FlightNoise(mission.seed, [number], loop.sensors.draws))
    watch.follow(flight, until_released=True)
    released, liftoff = computer.released(watch.memory.controller), flight.event("liftoff")
    if parachutes and released is not None and liftoff is not None:
        flight = fly(ep.replace(deploy_delay=ep.deploy_delay + released - liftoff.time))
    watch.follow(flight)
    moment = lambda state, t: Moment(state, t, *(float(np.interp(t, flight.time, flight.data[name])) for name in ("altitude", "speed")))  # noqa: E731
    moments = [moment(state, t) for state, t in computer.timeline(watch.memory.controller)]
    problems = _problems(flight, moments, moment("released", released) if released is not None else None, parachutes)
    if (weak := check_launch(vehicle, computer.library).problem) and len(moments) > 1:
        problems.insert(0, weak)
    return Rehearsal(flight, moments, problems)


def _hand_over_parachutes(design: VehicleSpec) -> list[str]:
    """Let whatever opens at the apogee open ``ep.deploy_delay`` after liftoff instead. Returns the names."""
    devices = [p for stage in design.stages for p in stage.parts if isinstance(getattr(p, "trigger", None), RecoveryTrigger) and p.trigger.event == "apogee"]
    for device in devices:
        device.trigger = RecoveryTrigger(event="time", time=0.0)
    return [device.name for device in devices]


def _flight_computer(mission: MissionSpec, vehicle: "Vehicle", dt: float, store: "RunStore | None", *, base_dir: Path, vehicle_dir: Path) -> FirmwareController:
    match mission.controller:
        case FirmwareSpec() as spec:
            return FirmwareController.from_spec(spec, vehicle, dt=dt)
        case PolicySpec(checkpoint=checkpoint):
            file = base_dir / checkpoint
            export = export_policy(file if file.is_file() else checkpoint, vehicle=vehicle.spec, store=store, base_dir=vehicle_dir, class_name="RehearsedPolicy")
            return FirmwareController.from_spec(FirmwareSpec(), vehicle, dt=dt, policy=export.cpp)
        case other:
            raise ValueError(f"a {other.type!r} controller does not run on the flight computer; use 'firmware' for its own PID or a trained 'policy'")


class _Watch:
    """The flight computer of ``loop`` looking at flights that were recorded once per control tick."""

    def __init__(self, loop: "ClosedLoop", vehicle: "Vehicle", ep: EpisodeParams, noise: FlightNoise):
        self.loop, self.vehicle, self.ep, self.context = loop, vehicle, ep, vehicle.plant.context(ep)
        self.noise = noise      # that of the simulator, so that the sensors make the same mistakes again
        self.tick, self.memory = 0, None

    @torch.no_grad()
    def follow(self, flight: Flight, *, until_released: bool = False) -> None:
        """Go on from where it stopped, until it releases the parachute or until some seconds after touchdown."""
        time, state, out = self._relive(flight)
        while self.tick < len(time):
            now = slice(self.tick, self.tick + 1)
            t, x, seen = time[now], state[now], _rows(out, now)
            if self.memory is None:
                self.memory = self.loop.initial_memory(t, seen, x, self.context)
            noise = torch.as_tensor(self.noise.at(np.zeros(1, int), np.array([self.tick])))
            *_, self.memory = self.loop.tick(t, seen, x, self.context, self.memory, noise)
            self.tick += 1
            if until_released and self.loop.controller.released(self.memory.controller) is not None:
                return

    def _relive(self, flight: Flight) -> tuple[Tensor, Tensor, PlantOutput]:
        """Time (T, 1) and state at every tick, and what the sensors look at of the output of the plant."""
        dt, plant = self.loop.dt, self.vehicle.plant
        clock = np.arange(0.0, flight.time[-1] + _ON_THE_GROUND, dt)
        t, moving = torch.as_tensor(clock)[:, None], torch.as_tensor(clock <= flight.time[-1])[:, None]

        def recorded(channel: str) -> Tensor:
            columns = np.atleast_2d(flight.data[channel].T)
            return torch.as_tensor(np.column_stack([np.interp(clock, flight.time, column) for column in columns]))

        x = plant.layout.zeros(len(clock), dtype=t.dtype)
        x[:, S.POS], x[:, S.QUAT] = recorded("position"), recorded("quaternion")
        x[:, S.VEL], x[:, S.OMEGA] = moving * recorded("velocity"), moving * recorded("omega")
        x = plant.layout.project(x)

        air = plant.environment.sample(t, x[:, S.POS], self.ep.index(torch.zeros(len(clock), dtype=torch.long)))
        coriolis = 2.0 * cross(plant.environment.earth_rate_w.expand(len(clock), 3), x[:, S.VEL])
        to_world, zero = quat_to_matrix(x[:, S.QUAT]), torch.zeros_like(x[:, S.OMEGA])
        accel = moving * recorded("acceleration")
        return t, x, PlantOutput(
            xdot=torch.zeros_like(x), air=air, propulsion=None, aero=None, thrust=None, accel_w=accel,
            mass=MassState(recorded("mass"), torch.nn.functional.pad(recorded("cg"), (2, 0)), zero, torch.zeros_like(to_world), torch.zeros_like(to_world)),
            omega_dot=torch.as_tensor(np.gradient(x[:, S.OMEGA].numpy(), dt, axis=0)),
            specific_force_b=matvec(to_world.transpose(1, 2), accel + coriolis - air.gravity_w),
        )


def _rows(value: Any, index: slice) -> Any:
    """These rows of all tensors in a dataclass."""
    if isinstance(value, Tensor):
        return value[index]
    if value is None or isinstance(value, dict):
        return value
    return replace(value, **{name: _rows(getattr(value, name), index) for name in value.__dataclass_fields__})


def _problems(flight: Flight, moments: list[Moment], released: Moment | None, parachutes: list[str]) -> list[str]:
    """``released`` says when the flight computer let the parachute go, ``parachutes`` what there was to release."""
    entered = {m.state: m.time for m in moments}
    if "BOOST" not in entered:
        return ["The flight computer did not notice the launch. It stayed in ARMED down to the ground, with the nozzle centred and the parachute stowed. "
                "See LaunchDetector in flight/detect.h of the firmware"]
    problems = []
    if flight.event("lost_control"):
        problems.append("The rocket fell over while the motor burned")
    burnouts = [e.time for e in flight.events if e.name == "burnout"]
    if "COAST" in entered and burnouts and max(burnouts) - entered["COAST"] > _LATE:
        problems.append(f"The flight computer took the motor for burnt out {max(burnouts) - entered['COAST']:.1f} s too early")
    apogee = flight.event("apogee")
    if released is None:
        problems.append("The flight computer never released the parachute")
    elif released.speed > _GENTLE and apogee is not None:
        late = released.time - apogee.time
        problems.append(f"The flight computer released the parachute at {released.speed:.0f} m/s, {abs(late):.1f} s {'after' if late > 0 else 'before'} the top")
    if released is not None and flight.event("landing") and "LANDED" not in entered:
        problems.append(f"The flight computer did not notice the landing within {_ON_THE_GROUND:.0f} s")
    if not parachutes:
        problems.append("No recovery device of this vehicle opens at the apogee, so none was left to the flight computer")
    return problems
