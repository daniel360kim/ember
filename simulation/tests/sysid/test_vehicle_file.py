"""What a calibration changes in the vehicle file."""

import math

import numpy as np
import pytest
from synthetic import ROOT

from ember_sim.sim.mission import run_mission
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import DispersionSpec, EstimatorSpec, MissionSpec
from ember_sim.studio.configs import load_job
from ember_sim.sysid.vehicle_file import vehicle_changes


def mission(name: str) -> MissionSpec:
    return load_job("flight", ROOT / "configs" / "missions" / f"{name}.yaml", ["flights=1"])


def flown(spec: MissionSpec, parameters: dict | None = None):
    fixed = {name: {"distribution": "fixed", "low": value} for name, value in (parameters or {}).items()}
    return run_mission(spec.model_copy(update={"dispersions": DispersionSpec(parameters=fixed)})).flights[0]


def corrected(spec: MissionSpec, parameters: dict) -> tuple[MissionSpec, list]:
    """The mission with a vehicle file that has these parameters in it, and the changes that this took."""
    found = {name: value if isinstance(value, list) else [value] for name, value in parameters.items()}
    changes = list(vehicle_changes(compile_vehicle(spec.vehicle), found))
    return spec.model_copy(update={"vehicle": spec.vehicle.with_values({c.path: c.value for c in changes})}), changes


def test_a_finned_rocket_needs_no_correction_any_more():
    """Motor, drag and parachute as a flight has shown them. The rocket with the new file flies from the rod to the ground like the
    one with the old file and the parameters."""
    found = {"thrust_scale": 0.95, "burn_time_scale": 1.04, "propellant_mass_scale": 1.02, "ca_scale": 1.15, "chute_cd_scale": 1.2, "deploy_delay": 0.4}
    spec = mission("sparrow-drift")
    new, changes = corrected(spec, found)
    old, now, plain = flown(spec, found), flown(new), flown(spec)
    for name in ("apogee", "max_speed", "landing_speed", "flight_time"):
        assert now.summary[name] == pytest.approx(old.summary[name], rel=1e-4), name
        assert abs(plain.summary[name] / old.summary[name] - 1.0) > 0.005, name
    motor = new.vehicle.stages[0].motors[0].motor
    assert motor.name.endswith(", as flown") and "as flown, as flown" not in corrected(new, found)[0].vehicle.stages[0].motors[0].motor.name
    assert {name for c in changes for name in c.parameters} == set(found)


def test_a_steered_rocket_needs_no_correction_any_more():
    found = {"gimbal_bias": [math.radians(0.5), math.radians(-0.3)], "gimbal_gain": [1.12, 0.94], "gimbal_tau_scale": 1.3, "gimbal_rate_scale": 0.8,
             "gimbal_backlash": 0.004, "control_delay": 0.006}
    spec = mission("atlas-hop").model_copy(update={"estimator": EstimatorSpec(type="truth")})
    new, changes = corrected(spec, found)
    assert {c.path.rpartition(".")[2] for c in changes} == {"zero_deg", "travel", "time_constant", "rate_limit_deg_s", "backlash_deg", "command_delay"}
    old, now, plain = flown(spec, found), flown(new), flown(spec)
    lean = lambda flight: np.interp(np.arange(0.5, 3.2, 0.1), flight.time, flight.data["tilt"])  # noqa: E731
    np.testing.assert_allclose(lean(now), lean(old), atol=1e-5)
    assert np.abs(lean(plain) - lean(old)).max() > 0.01


def test_a_change_says_what_stood_there():
    """Relative to that a calibration has found what it did. A flight of a vehicle that says something else by now cannot be corrected by it."""
    spec = mission("atlas-hop").vehicle.with_values({"aero.drag_factor": 1.1})
    changes = {c.path: c for c in vehicle_changes(compile_vehicle(spec), {"ca_scale": [1.2], "thrust_scale": [0.95], "gimbal_gain": [1.0, 1.1]})}
    drag, motor, travel = (changes[path] for path in ("aero.drag_factor", "stages.0.motors.0.motor", "stages.0.motors.0.gimbal.travel"))
    assert (drag.before, drag.value) == (1.1, 1.32) and motor.before == "Estes F15" and (travel.before, travel.value) == ([1.0, 1.0], [1.0, 1.1])
    again, = vehicle_changes(compile_vehicle(spec.with_values({motor.path: motor.value})), {"burn_time_scale": [1.02]})
    assert again.before == motor.value


def test_what_has_no_place_in_the_file_is_left_out():
    vehicle = compile_vehicle(mission("sparrow-drift").vehicle)
    assert not list(vehicle_changes(vehicle, {"wind_offset": [1.0, 0.0, 0.0], "dry_mass_scale": [1.05], "cp_shift": [0.01], "gimbal_gain": [1.1, 1.0]}))
