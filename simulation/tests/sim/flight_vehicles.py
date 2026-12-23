"""Small vehicles with closed-form flights, compiled by the same code as real ones."""

from __future__ import annotations

import torch
from support.reference_models import UniformEnvironment

from ember_sim.core.params import EpisodeParams
from ember_sim.sim.flight import FlightSimulator
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import AeroOptions, LaunchSpec, PhysicsOptions, SimulationSpec, VehicleSpec
from ember_sim.spec.vehicle import BodyTube, Ignition, MassPart, MotorMount, NoseCone, Parachute, RecoveryTrigger, Stage, ThrustCurve

F64 = torch.float64
G = 9.81
VACUUM = PhysicsOptions(aerodynamics=False, mass_flow_forces=False, altitude_thrust=False)


def motor(thrust=30.0, burn=2.0, exhaust_speed=1000.0, **mount) -> MotorMount:
    """Constant thrust. The curve rises and falls within a millisecond."""
    propellant = thrust * burn / exhaust_speed
    curve = ThrustCurve(time=[0.0, burn], thrust=[thrust, thrust], propellant_mass=propellant, total_mass=propellant + 0.05, diameter=0.03, length=0.1,
                        exit_diameter=0.01)
    return MotorMount(motor=curve, **mount)


def stage(name="sustainer", *, length=0.6, mass=0.8, nose=True, motors=(), parts=(), **kw) -> Stage:
    """A 60 mm tube whose mass is one block in the middle."""
    body = ([NoseCone(length=0.15, diameter=0.06, material="cardboard")] if nose else []) + [BodyTube(length=length, diameter=0.06, material="cardboard")]
    block = MassPart(name="block", mass=mass, length=0.4 * length, diameter=0.05, placement={"anchor": "middle"})
    return Stage(name=name, body=body, motors=list(motors), parts=[block, *parts], **kw)


def chute(event="apogee", *, name="chute", diameter=1.0, cd=0.8, **trigger) -> Parachute:
    trigger = RecoveryTrigger(event=event, **trigger)
    return Parachute(name=name, diameter=diameter, cd=cd, mass=0.0, placement={"anchor": "fore", "offset": -0.02}, trigger=trigger)


def vehicle(*stages: Stage, **kw) -> VehicleSpec:
    return VehicleSpec(name="test", stages=list(stages), **kw)


def simulator(spec: VehicleSpec, *, rho=0.0, wind=(0.0, 0.0, 0.0), launch=None, physics=VACUUM, loop=None, environment=None, rhs=None,
              **settings) -> FlightSimulator:
    launch = launch or LaunchSpec(mode="pad")
    environment = environment or UniformEnvironment(g=G, rho=rho, wind=wind)
    settings = SimulationSpec(**{"rtol": 1e-7, "atol": 1e-9, "dt_max": 1.0, **settings})
    return FlightSimulator(compile_vehicle(spec, environment, launch, physics=physics), settings, launch, loop, rhs=rhs)


def nominal(n=1, **changes) -> EpisodeParams:
    return EpisodeParams.nominal(n, dtype=F64).replace(**changes)


def fly(spec: VehicleSpec, **kw):
    """The only flight of a simulator made with these arguments."""
    return simulator(spec, **kw).fly(nominal())[0]


__all__ = ["AeroOptions", "F64", "G", "Ignition", "LaunchSpec", "PhysicsOptions", "VACUUM", "chute", "fly", "motor", "nominal", "simulator", "stage", "vehicle"]
