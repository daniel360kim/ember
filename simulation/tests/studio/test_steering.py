"""The gimbal against the air, checked with the equations of motion that fly the rocket."""

import math

import numpy as np
import pytest
import torch

from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics.actuators import GimbalServo
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import VehicleSpec
from ember_sim.spec.vehicle import Gimbal, ThrustCurve
from ember_sim.studio.analysis import Design
from ember_sim.studio.steering import _Burn


@pytest.fixture
def atlas(root):
    return VehicleSpec.from_yaml(root / "configs" / "vehicles" / "atlas.yaml")


def steer(spec, folder):
    return Design(spec, folder).analysis()["steering"]


def test_moments_are_those_of_the_flight_model(atlas, tmp_path):
    answer = steer(atlas, tmp_path)
    design = Design(atlas, tmp_path)
    burn = _Burn(design, design.motors[0])
    speed, degree = answer["top_speed"], math.radians(1.0)
    at = list(answer["speed"]).index(speed)

    vehicle = compile_vehicle(atlas)
    plant = vehicle.plant
    ctx = plant.context(EpisodeParams.nominal(3, dtype=torch.float64), ignite=True)
    ctx = ctx.replace(on_rail=torch.zeros_like(ctx.on_rail))
    x = plant.layout.zeros(3, dtype=torch.float64)
    x[:, S.QUAT] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    # Straight ahead, then 0.1 deg of incidence towards +x, then 0.1 deg of deflection towards +x.
    small = 0.1 * degree
    x[:, S.VEL] = speed * torch.tensor([[0.0, 0.0, 1.0], [math.sin(small), 0.0, math.cos(small)], [0.0, 0.0, 1.0]], dtype=torch.float64)
    x[2, S.GIMBAL] = torch.tensor([small, 0.0], dtype=torch.float64)
    out = plant.evaluate(torch.full((3, 1), burn.dying, dtype=torch.float64), x, torch.zeros(3, plant.controls.dim, dtype=torch.float64), ctx)
    moment = (out.aero.moment_b + out.thrust.moment_b)[:, 1].numpy() / 0.1

    # Incidence towards +x and CP ahead of the CG: the air pushes the nose towards -x, about -y, and further away from the wind.
    # Thrust towards +x at the tail turns the nose the same way. So both have the sign of -y.
    assert -(moment[1] - moment[0]) == pytest.approx(answer["aero"][at], rel=0.01)
    assert -(moment[2] - moment[0]) == pytest.approx(answer["gimbal"][at], rel=0.01)
    assert answer["min_gain"] == pytest.approx(answer["aero"][at] / answer["gimbal"][at])
    assert answer["max_incidence_deg"] == pytest.approx(5.0 / answer["min_gain"])
    assert answer["growth_rate"] == pytest.approx(math.sqrt(answer["aero"][at] / degree / float(out.mass.inertia[0, 0, 0])), rel=0.01)


def test_top_speed_and_balance(atlas, tmp_path):
    answer = steer(atlas, tmp_path)
    # An F15 gives 48.8 N s; a rocket of 0.77 kg that burns 60 g loses 3.4 s of gravity, and a little to drag.
    assert 0.9 < answer["top_speed"] / (48.8 / 0.745 - 9.81 * 3.3) < 1.0
    speed, aero, gimbal = (np.array(answer[k]) for k in ("speed", "aero", "gimbal"))
    balance = answer["balance_speed"]
    assert np.interp(balance, speed, aero) == pytest.approx(np.interp(balance, speed, gimbal), rel=0.02)
    assert speed[-1] > max(balance, answer["top_speed"]) and answer["top_speed"] in speed


def test_a_motor_that_lifts_off_at_once(atlas, tmp_path):
    """At rest the gimbal is judged by the thrust that lifts the rocket, not by the zero at ignition."""
    atlas.stages[0].motors[0].motor = ThrustCurve(time=[0.0, 0.02, 7.5, 7.6], thrust=[0.0, 15.0, 11.0, 0.0], propellant_mass=0.062, total_mass=0.128, diameter=0.029, length=0.124)
    answer = steer(atlas, tmp_path)
    assert min(answer["gimbal"]) > 0.03 and 0.5 < answer["min_gain"] < 2.0


def test_a_nozzle_that_turns_less_far_than_it_is_told_needs_more_gain(atlas, tmp_path):
    plain = steer(atlas, tmp_path)
    atlas.stages[0].motors[0].gimbal.travel = (1.1, 0.8)
    answer = steer(atlas, tmp_path)
    assert answer["min_gain"] == pytest.approx(plain["min_gain"] / 0.8) and answer["max_incidence_deg"] == pytest.approx(0.8 * plain["max_incidence_deg"])


def test_a_nozzle_that_stands_off_the_middle_reaches_less_far_to_one_side(atlas, tmp_path):
    """With its servos at their stops the thrust leans by 5.0 and 6.0 degrees in x, by 3.0 and 5.0 in y, as in the flight model."""
    plain = steer(atlas, tmp_path)
    gimbal = atlas.stages[0].motors[0].gimbal
    gimbal.zero_deg, gimbal.travel = (0.5, -1.0), (1.1, 0.8)
    stops = torch.deg2rad(torch.tensor([[5.0, 5.0], [-5.0, -5.0]], dtype=torch.float64))
    weakest = float(torch.rad2deg(GimbalServo(gimbal).nozzle(stops, EpisodeParams.nominal(2, dtype=torch.float64))).abs().min())
    answer = steer(atlas, tmp_path)
    assert weakest == pytest.approx(3.0) and answer["reach_deg"] == pytest.approx(weakest / 0.8) and plain["reach_deg"] == 5.0
    assert answer["max_incidence_deg"] == pytest.approx(weakest / 5.0 * plain["max_incidence_deg"])


def test_when_the_answer_is_no(atlas, tmp_path):
    stage = atlas.stages[0]
    stage.motors[0].gimbal.pivot = 0.6  # ahead of the CG: deflection now turns the rocket the wrong way
    answer = steer(atlas, tmp_path)
    assert max(answer["gimbal"]) < 0 and answer["min_gain"] is None

    stage.motors[0].gimbal.pivot = 0.07
    stage.motors[0].ignition.event = "never"
    answer = steer(atlas, tmp_path)
    assert answer["top_speed"] is None and answer["min_gain"] is None and answer["balance_speed"] > 30

    stage.motors[0].gimbal.moving_mass = 50.0
    a = Design(atlas, tmp_path).analysis()
    assert a["steering"] is None and "moving mass" in a["warnings"][-1]
    stage.motors[0].gimbal = None
    assert Design(atlas, tmp_path).analysis()["steering"] is None


def test_finned_rocket_needs_no_gain(root, tmp_path):
    spec = VehicleSpec.from_yaml(root / "configs" / "vehicles" / "sparrow.yaml")
    spec.stages[0].motors[0].gimbal = Gimbal(pivot=0.05)
    answer = steer(spec, tmp_path)
    assert answer["min_gain"] == 0.0 and answer["max_incidence_deg"] is None and answer["growth_rate"] == 0.0 and answer["balance_speed"] is None
    assert max(answer["aero"]) <= 0


def test_gimbal_on_the_upper_stage(atlas, tmp_path):
    """The booster has dropped off by the time the gimbal works, so it does not count."""
    alone = Design(atlas, tmp_path)
    booster = {
        "name": "booster", "body": [{"type": "body_tube", "name": "can", "length": 0.3, "diameter": 0.076}],
        "motors": [{"name": "kicker", "motor": "Estes F15"}],
    }
    both = atlas.model_dump(mode="json", by_alias=True)
    both["stages"].append(booster)
    both["stages"][0]["motors"][0]["ignition"] = {"event": "burnout", "after": "kicker"}
    answer = steer(VehicleSpec.model_validate(both), tmp_path)
    assert answer["mount"] == "main" and answer["top_speed"] is None
    assert answer["pivot"] == pytest.approx(0.3 + 0.07), "from the tail of the complete vehicle"
    expected = _Burn(alone, alone.motors[0])
    assert answer["gimbal"][5] == pytest.approx(math.radians(1.0) * expected.at(np.array([np.inf]))[1][0], rel=1e-6)
