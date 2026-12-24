"""A flight in which the flight computer decides everything, and what to think of its decisions.

::

    r = rehearse(mission)
    r.moments       # ARMED at 0 s, BOOST at 0.29 s, COAST at 3.55 s, ...
    r.problems      # what a flier should know before trying this

A mission with the controller 'firmware' flies in the same way. Here a trained policy can be on the flight
computer, too, and the flight computer is watched until some seconds after touchdown.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..dynamics.compiled import CompiledPlant
from ..sim.assemble import build_loop
from ..sim.dispersion import sample_dispersions
from ..sim.flight import FlightSimulator
from ..sim.result import Flight, FlightEvent
from ..sim.statistics import GENTLE
from ..sim.vehicle import compile_vehicle, find_vehicle
from ..spec.control import EstimatorSpec, FirmwareSpec, GuidanceSpec, PolicySpec
from ..spec.mission import MissionSpec
from .export import export_policy
from .firmware import FirmwareController, check_launch

if TYPE_CHECKING:
    from ..runs import RunStore
    from ..sim.vehicle import Vehicle

_ON_THE_GROUND = 12.0       # s for which the flight computer is watched after touchdown. It takes 5 to be sure of it, and may start over once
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
        number: which flight of a Monte Carlo batch; 0 is the nominal one. It has the rocket and the weather of that
            flight but other sensor noise, because the flights of a batch draw theirs together.
        store: where run ids are looked up; the default run folder when omitted.
        base_dir: folder that file names in the mission start from.
    """
    design, folder = find_vehicle(mission.vehicle, base_dir)
    vehicle = compile_vehicle(design, mission.environment, mission.launch, physics=mission.simulation.physics, base_dir=folder)
    dt = 1.0 / design.avionics.control_rate
    computer = _flight_computer(mission, vehicle, dt, store, base_dir=Path(base_dir or "."), vehicle_dir=folder)
    loop = build_loop(vehicle, estimator=EstimatorSpec(type="mahony"), guidance=GuidanceSpec(), controller=computer, dt=dt)
    settings = mission.simulation.model_copy(update={"stop": "landing", "dtype": "float64", "device": None})
    simulator = FlightSimulator(vehicle, settings, mission.launch, loop, rhs=CompiledPlant, ground_time=_ON_THE_GROUND)
    ep = sample_dispersions(mission.dispersions, number + 1, mission.seed).index(slice(number, None))

    flight = simulator.fly(ep, seed=mission.seed + number)[0]
    moments = [Moment(e.detail, e.time, e.altitude, e.speed) for e in flight.events if e.name == "flight_computer"]
    problems = _problems(flight, moments, flight.event("release"), simulator.timeline.waiting_devices)
    if (weak := check_launch(vehicle, computer.library).problem) and len(moments) > 1:
        problems.insert(0, weak)
    return Rehearsal(flight, moments, problems)


def _flight_computer(mission: MissionSpec, vehicle: "Vehicle", dt: float, store: "RunStore | None", *, base_dir: Path, vehicle_dir: Path) -> FirmwareController:
    match mission.controller:
        case FirmwareSpec() as spec:
            return FirmwareController.from_spec(spec.model_copy(update={"opens_parachute": True}), vehicle, dt=dt)
        case PolicySpec(checkpoint=checkpoint):
            file = base_dir / checkpoint
            export = export_policy(file if file.is_file() else checkpoint, vehicle=vehicle.spec, store=store, base_dir=vehicle_dir, class_name="RehearsedPolicy")
            return FirmwareController.from_spec(FirmwareSpec(), vehicle, dt=dt, policy=export.cpp)
        case other:
            raise ValueError(f"a {other.type!r} controller does not run on the flight computer; use 'firmware' for its own PID or a trained 'policy'")


def _problems(flight: Flight, moments: list[Moment], released: FlightEvent | None, parachutes: list[str]) -> list[str]:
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
    apogee, landing = flight.event("apogee"), flight.event("landing")
    if released is None or landing is not None and released.time > landing.time:
        problems.append("The flight computer never released the parachute" + (" before the rocket was down" if released else ""))
    elif released.speed > GENTLE and apogee is not None:
        late = released.time - apogee.time
        problems.append(f"The flight computer released the parachute at {released.speed:.0f} m/s, {abs(late):.1f} s {'after' if late > 0 else 'before'} the top")
    if released is not None and landing is not None and "LANDED" not in entered:
        problems.append(f"The flight computer did not notice the landing within {_ON_THE_GROUND:.0f} s")
    if not parachutes:
        problems.append("No recovery device of this vehicle opens at the apogee, so none was left to the flight computer")
    return problems
