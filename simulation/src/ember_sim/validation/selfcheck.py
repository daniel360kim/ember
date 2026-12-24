"""Does this installation compute what it should?

Every check either flies something whose answer is known without this program, or gets one answer in two ways
that share as little as possible. The tests in the repository do the same for every part of Ember and in far more
cases. These few can be run by anyone within a minute, with ``ember verify``, on the computer that the results
will come from: its processor and its compiler have a share in them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Callable, Iterator

import numpy as np
import torch
from torch import Tensor, nn

from ..core.integrate import rk4_step
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import AirState
from ..deploy.native import find_compiler
from ..dynamics.compiled import CompiledPlant
from ..dynamics.interfaces import EpisodeContext
from ..environment import build_environment
from ..sim.dispersion import sample_dispersions, usual_dispersions
from ..sim.flight import FlightSimulator
from ..sim.mission import simulator_for
from ..sim.result import Flight
from ..sim.vehicle import Vehicle, compile_vehicle
from ..spec import (BodyTube, EnvironmentSpec, EstimatorSpec, Gimbal, LaunchSpec, MissionSpec, MotorMount, NoseCone, Parachute,
                    PhysicsOptions, PidSpec, SimulationSpec, Stage, Turbulence, VehicleSpec, Wind)
from ..spec.vehicle import AeroOptions, MassPart, RecoveryTrigger, ThrustCurve

F64 = torch.float64
G = 9.81            # m/s^2
EXHAUST = 1000.0    # m/s, of the motor below
EXACT = PhysicsOptions(aerodynamics=False, mass_flow_forces=False, altitude_thrust=False)


@dataclass(frozen=True)
class Check:
    """One comparison, and the largest difference that is ``allowed``, relative to the known value."""

    name: str
    known: float
    found: float
    unit: str
    because: str        # how the known value is known
    allowed: float

    @property
    def difference(self) -> float:
        return abs(self.found / self.known - 1.0)

    @property
    def digits(self) -> int:
        """How many digits of the two agree. Nobody can tell more than 15 of them apart."""
        return int(-math.log10(max(self.difference, 1e-15))) if self.difference < 1.0 else 0

    @property
    def passed(self) -> bool:
        return self.difference <= self.allowed      # which is false for nan


class _SameEverywhere(nn.Module):
    """Air and gravity that do not change with height, for which there are solutions on paper."""

    def __init__(self, density: float):
        super().__init__()
        self.density = density
        self.register_buffer("earth_rate_w", torch.zeros(3, dtype=F64))

    def sample(self, t: Tensor, pos_w: Tensor, ep: EpisodeParams) -> AirState:
        one, still = torch.ones_like(pos_w[:, :1]), torch.zeros_like(pos_w)
        down = still + still.new_tensor([0.0, 0.0, -G])
        return AirState(one * self.density, one * 101325.0, one * 288.15, one * 340.3, one * 1.8e-5, still, down)


def run_checks() -> Iterator[Check]:
    """All of them, one after the other, as they are done. Without a compiler there is no native code to look at."""
    for part in (_without_air, _with_air, _standard_atmosphere, _gradient, *([_native_code] if find_compiler() else []), _batch):
        yield from part()


def _rocket(burn: float = 2.0, canopy: Parachute | None = None, aero: AeroOptions | None = None) -> VehicleSpec:
    """A 60 mm tube of 0.8 kg with a motor that pushes with 30 N, or without a motor."""
    block = MassPart(name="block", mass=0.8, length=0.24, diameter=0.05, placement={"anchor": "middle"})
    stage = Stage(
        body=[NoseCone(length=0.15, diameter=0.06, material="cardboard"), BodyTube(length=0.6, diameter=0.06, material="cardboard")],
        parts=[block, *([canopy] if canopy else [])], motors=[MotorMount(motor=_constant_thrust(burn))] if burn > 0 else [],
    )
    return VehicleSpec(name="check", stages=[stage], aero=aero or AeroOptions())


def _constant_thrust(burn: float) -> ThrustCurve:
    propellant = 30.0 * burn / EXHAUST
    return ThrustCurve(time=[0.0, burn], thrust=[30.0, 30.0], propellant_mass=propellant, total_mass=propellant + 0.05, diameter=0.03, length=0.1, exit_diameter=0.01)


def _fly(rocket: VehicleSpec, density: float, physics: PhysicsOptions, launch: LaunchSpec | None = None, stop: str = "landing", **parameters) -> Flight:
    launch = launch or LaunchSpec(mode="pad")
    vehicle = compile_vehicle(rocket, _SameEverywhere(density), launch, physics=physics)
    settings = SimulationSpec(rtol=1e-8, atol=1e-10, dt_max=1.0, stop=stop)
    return FlightSimulator(vehicle, settings, launch).fly(EpisodeParams.nominal(1, dtype=F64).replace(**parameters))[0]


def _without_air() -> Iterator[Check]:
    flight = _fly(_rocket(), 0.0, EXACT)
    lift, out, top = (flight.event(name) for name in ("liftoff", "burnout", "apogee"))
    before, after = (flight.data["mass"][np.searchsorted(flight.time, e.time)] for e in (lift, out))
    speed = lift.speed + EXHAUST * math.log(before / after) - G * (out.time - lift.time)
    yield Check("speed at burnout without air", speed, out.speed, "m/s", "rocket equation", 1e-6)
    yield Check("height gained after burnout without air", speed**2 / (2 * G), top.altitude - out.altitude, "m", "v² / 2g", 1e-5)

    tumbling = _fly(_rocket(), 0.0, PhysicsOptions(aerodynamics=False), thrust_offset=[1e-3, 0.0])
    d, coast = tumbling.data, tumbling.time >= tumbling.event("burnout").time
    energy = 0.5 * d["mass"] * d["speed"] ** 2 + d["mass"] * G * d["altitude"] + 0.5 * (d["inertia"] * d["omega"] ** 2).sum(-1)
    yield Check("energy of a tumbling rocket until it lands", energy[coast][0], energy[coast][-1], "J", "it is conserved", 1e-5)


def _with_air() -> Iterator[Check]:
    density, cd = 1.2, 0.6
    flight = _fly(_rocket(burn=1.0, aero=AeroOptions(cd_override=cd)), density, PhysicsOptions(altitude_thrust=False, power_on_base_drag=False), stop="apogee")
    out, top, mass = flight.event("burnout"), flight.event("apogee"), flight.data["mass"][-1]
    limit = math.sqrt(2 * mass * G / (density * cd * math.pi * 0.03**2))        # m/s, at which it would fall
    gained = limit**2 / (2 * G) * math.log(1 + (out.speed / limit) ** 2)
    yield Check("height gained after burnout with drag", gained, top.altitude - out.altitude, "m", "solution on paper for quadratic drag", 1e-4)

    canopy = Parachute(diameter=1.0, cd=0.8, mass=0.0, placement={"anchor": "fore", "offset": -0.02}, trigger=RecoveryTrigger(event="apogee"))
    drop = _fly(_rocket(burn=0.0, canopy=canopy), density, PhysicsOptions(aerodynamics=False), LaunchSpec(mode="free", height=100.0))
    steady = math.sqrt(2 * drop.data["mass"][0] * G / (density * 0.8 * math.pi / 4))
    yield Check("landing speed under a parachute", steady, drop.summary["landing_speed"], "m/s", "drag equals weight", 1e-5)


def _standard_atmosphere() -> Iterator[Check]:
    air = build_environment(EnvironmentSpec())
    height = torch.tensor([[0.0, 0.0, 5000.0], [0.0, 0.0, 11000.0]], dtype=F64)
    state = air.sample(torch.zeros(2, 1, dtype=F64), height, EpisodeParams.nominal(2, dtype=F64))
    table = "US Standard Atmosphere 1976"
    yield Check("air density at 5 km", 0.73643, float(state.density[0]), "kg/m³", table, 1e-3)
    yield Check("air pressure at 11 km", 22699.9, float(state.pressure[1]), "Pa", table, 1e-3)


def _gradient() -> Iterator[Check]:
    """Training follows such slopes. They come out of the native code backwards; the flights to compare with do not use it."""
    mission = _steered(Turbulence())        # gusts are tables, whose corners spoil differences
    plant = _vehicle(mission).plant
    native, nozzle = CompiledPlant(plant, background=False), torch.tensor([[0.01, -0.005]], dtype=F64)

    def height(step: Callable[..., Tensor], thrust: Tensor) -> Tensor:
        """After a second of flight that begins at 10 m/s, with that share of the usual thrust, in m."""
        ctx = plant.context(EpisodeParams.nominal(1, dtype=F64).replace(thrust_scale=thrust), ignite=True)
        t, x, ctx = torch.zeros(1, 1, dtype=F64), plant.launch_state(ctx).clone(), ctx.replace(on_rail=torch.zeros(1, 1, dtype=F64))
        x[:, S.VEL] += torch.tensor([0.0, 0.0, 10.0], dtype=F64)
        for _ in range(50):
            x, t = step(t, x, nozzle, ctx, 0.02), t + 0.02
        return x[0, 2]

    def eager(t: Tensor, x: Tensor, u: Tensor, ctx: EpisodeContext, dt: float) -> Tensor:
        return rk4_step(lambda t, x: plant(t, x, u, ctx), t, x, dt)

    thrust = torch.ones(1, 1, dtype=F64, requires_grad=True)
    slope, = torch.autograd.grad(height(native.step, thrust), thrust)
    with torch.no_grad():
        more, less = (float(height(eager, thrust + change)) for change in (1e-5, -1e-5))
    yield Check("height won per share of thrust", (more - less) / 2e-5, float(slope), "m", "two flights with a little more and less thrust", 1e-6)


def _native_code() -> Iterator[Check]:
    mission = _steered()
    slow, fast = (_fly_mission(mission, EpisodeParams.nominal(1, dtype=F64), rhs)[0] for rhs in (None, partial(CompiledPlant, background=False)))
    leaning = [float(np.degrees(f.data["tilt"][f.time <= f.event("burnout").time].max())) for f in (slow, fast)]
    same = "the same flight in Python"
    yield Check("apogee, in native code", slow.summary["apogee"], fast.summary["apogee"], "m", same, 1e-6)
    yield Check("distance of the landing from the pad, in native code", slow.summary["drift"], fast.summary["drift"], "m", same, 1e-6)
    yield Check("largest tilt while the motor burns, in native code", *leaning, "°", same, 1e-6)


def _batch() -> Iterator[Check]:
    mission = _steered().model_copy(update={"estimator": EstimatorSpec(type="truth")})      # sensor noise goes by the number of a flight, which is 0 alone
    many = sample_dispersions(usual_dispersions(_vehicle(mission).configurations[0].built.geometry), 6, seed=3)
    together, alone = _fly_mission(mission, many)[-1], _fly_mission(mission, many.index(slice(5, 6)))[0]
    yield Check("apogee of a flight among others", alone.summary["apogee"], together.summary["apogee"], "m", "the same flight alone", 1e-6)


def _steered(turbulence: Turbulence = Turbulence(model="dryden", intensity=0.15)) -> MissionSpec:
    """A finless rocket that its gimbal holds upright in the wind, with everything on board that a flight has."""
    rocket = VehicleSpec(name="check", stages=[Stage(
        body=[NoseCone(length=0.15, diameter=0.076), BodyTube(length=0.8, diameter=0.076)],
        parts=[Parachute(diameter=0.7), MassPart(mass=0.3, placement={"anchor": "fore", "offset": -0.1})],
        motors=[MotorMount(motor="Estes F15", gimbal=Gimbal(pivot=0.07))],
    )])
    weather = EnvironmentSpec(wind=Wind(model="power_law", speed=3.0), turbulence=turbulence)
    return MissionSpec(vehicle=rocket, environment=weather, launch=LaunchSpec(mode="rail"), controller=PidSpec(), estimator=EstimatorSpec(type="mahony"),
                       simulation=SimulationSpec(rtol=1e-7, atol=1e-8))


def _vehicle(mission: MissionSpec) -> Vehicle:
    return compile_vehicle(mission.vehicle, mission.environment, mission.launch, physics=mission.simulation.physics)


def _fly_mission(mission: MissionSpec, ep: EpisodeParams, rhs: Callable | None = CompiledPlant) -> list[Flight]:
    return simulator_for(mission, _vehicle(mission), rhs=rhs).fly(ep, seed=1)
