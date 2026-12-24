"""A small thrust-vectored rocket that burns for half a second, so that dispersed boosts fit into a test."""

from __future__ import annotations

import pytest
from sim.flight_vehicles import chute, motor, stage, vehicle

from ember_sim.dynamics import compiled
from ember_sim.spec import Avionics, DispersionSpec, Gimbal, PidSpec, VehicleSpec

#: Holds the hopper upright without hunting.
GENTLE = PidSpec(kp=0.4, ki=0.0, kd=0.04)
#: The motor points up to 2.6 degrees to the side, which tips the rocket by up to 18 before GENTLE has caught it. The mass hardly matters.
CROOKED = DispersionSpec(parameters={"thrust_misalign": {"low": -0.045, "high": 0.045}, "dry_mass_scale": {"low": 0.99, "high": 1.01}})


def hopper() -> VehicleSpec:
    """Finless, 0.8 kg, thrust three times its weight, steered 50 times a second. The gimbal is five times as
    effective as that of the Atlas."""
    gimbal = Gimbal(pivot=0.08, limit_deg=8.0, time_constant=0.02, rate_limit_deg_s=300.0)
    only = stage(length=0.5, mass=0.7, motors=[motor(thrust=25.0, burn=0.5, gimbal=gimbal)], parts=[chute()])
    return vehicle(only, avionics=Avionics(control_rate=50.0))


@pytest.fixture(scope="module")
def eager():
    """Building native code for the small rocket would take longer than flying it."""
    patch = pytest.MonkeyPatch()
    patch.setattr(compiled, "CompiledPlant", lambda plant, **_: plant)
    yield
    patch.undo()
