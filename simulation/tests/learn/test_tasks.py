"""Where episodes start, how the ignition height of a landing is found, and what counts as success."""

import math

import numpy as np
import pytest
import torch
from small_runs import F64, NOMINAL, atlas, make_env, training

from ember_sim.control.base import NavState, Reference
from ember_sim.control.linearize import vertical_flight
from ember_sim.core.constants import G0
from ember_sim.core.math3d import body_axis_w, quat_exp, quat_mul, quat_rotate, tilt_angle
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.learn.env import build_vehicle
from ember_sim.learn.policy import IgnitionRule, vehicle_facts
from ember_sim.learn.randomize import largest, ramp, sample_episodes
from ember_sim.learn.tasks import Ascent, Landing, aft_height, attitude_miss, in_ball, in_disc, landing_burn
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import (
    AscentTask, AttitudeKnot, CostWeights, Dispersion, DispersionSpec, EnvironmentSpec, GuidanceSpec, LandingTask, LaunchSpec, VehicleSpec,
)


def fresh(task, envs=400, **kw):
    """Fresh episodes as the environment starts them."""
    env = make_env(training(task, envs=envs, **kw), dtype=F64)
    env.reset()
    return env, env.state


def test_pad_episodes_stand_at_rest_on_a_tilted_pad():
    env, s = fresh(AscentTask(start="pad", initial_tilt_deg=4.0), envs=64)
    guide, ep = env.plant.guide, s.ctx.ep
    torch.testing.assert_close(guide.travel(s.x[:, S.POS], s.cg, ep), torch.zeros(64, 1, dtype=F64), atol=1e-12, rtol=0)
    torch.testing.assert_close(body_axis_w(s.x[:, S.QUAT]), guide.direction(ep), atol=1e-12, rtol=0)
    assert (s.ctx.on_rail == 1).all() and (s.t == 0).all() and not s.x[:, S.VEL.start:].any()
    tilt = torch.rad2deg(tilt_angle(s.x[:, S.QUAT]))
    assert 3.0 < tilt.max() < 4.0 + math.degrees(math.hypot(0.0175, 0.0175)) + 0.1, "the task's tilt plus the error of the pad"


def test_flight_episodes_start_on_the_nominal_climb():
    env, s = fresh(AscentTask(start="flight", initial_tilt_deg=6.0, initial_rate_deg_s=20.0), randomization=NOMINAL)
    clock = s.t[:, 0].numpy()
    order = np.argsort(clock)
    pad, climb = vertical_flight(atlas(), [0.0, *clock[order]]).state.split([1, 400])
    speed = s.x[:, S.VEL].norm(dim=-1).numpy()[order]
    np.testing.assert_allclose(speed, climb[:, 9], rtol=3e-3)
    height = aft_height(s.x, env.plant.evaluate(s.t, s.x, torch.zeros(400, 2, dtype=F64), s.ctx)).numpy()[order]
    np.testing.assert_allclose(height, climb[:, 2] - pad[0, 2], atol=0.03, rtol=3e-3)
    assert height.min() > 0.9 and clock.max() < 0.9 * env.task.facts.burn_time + 1e-9 and np.ptp(clock) > 2.0
    assert (s.ctx.on_rail == 0).all() and torch.rad2deg(s.x[:, S.OMEGA].norm(dim=-1)).max() == pytest.approx(20.0, rel=0.05)
    sideways = torch.linalg.vecdot(s.x[:, S.VEL] / s.x[:, S.VEL].norm(dim=-1, keepdim=True), body_axis_w(s.x[:, S.QUAT])).clamp(max=1).acos()
    assert (sideways <= tilt_angle(s.x[:, S.QUAT])[:, 0] + 1e-6).all(), "the path lies between the vertical and the axis of the rocket"


def test_flight_episodes_start_on_the_pitch_programme():
    profile = [AttitudeKnot(time=0.0), AttitudeKnot(time=1.0, tilt_deg=20.0, azimuth_deg=90.0)]
    task = AscentTask(start="flight", initial_tilt_deg=2.0, initial_rate_deg_s=0.0, guidance=GuidanceSpec(type="attitude_profile", profile=profile))
    _, s = fresh(task, randomization=NOMINAL)
    late = s.t[:, 0] > 1.0
    east = torch.tensor([math.sin(math.radians(20.0)), 0.0, math.cos(math.radians(20.0))], dtype=F64)
    for direction in (body_axis_w(s.x[:, S.QUAT]), s.x[:, S.VEL] / s.x[:, S.VEL].norm(dim=-1, keepdim=True)):
        off = torch.rad2deg((direction[late] @ east).clamp(max=1.0).acos())
        assert late.sum() > 200 and off.max() < 2.01 and off.mean() > 0.5
    turning = (s.t[:, 0] > 0.6) & (s.t[:, 0] < 0.9)
    assert s.x[turning, S.OMEGA].norm(dim=-1).min() > math.radians(5.0), "still turning at the rate of the programme"


def test_mixed_starts_are_half_and_half():
    _, s = fresh(AscentTask(start="mixed"))
    assert 0.4 < float(s.ctx.on_rail.mean()) < 0.6


def test_random_directions_are_even():
    u = torch.rand(20000, 3, generator=torch.Generator().manual_seed(0), dtype=F64)
    disc, ball = in_disc(u[:, :2], 2.0), in_ball(u, 3.0)
    assert float((disc.norm(dim=-1) < 1.0).double().mean()) == pytest.approx(1 / 4, abs=0.01)
    assert float((ball.norm(dim=-1) < 1.5).double().mean()) == pytest.approx(1 / 8, abs=0.01)
    assert disc.mean(0).abs().max() < 0.03 and ball.mean(0).abs().max() < 0.05
    assert float(ball[:, 2].std()) == pytest.approx(float(ball[:, 0].std()), rel=0.03)


def test_attitude_miss_is_the_squared_tilt_and_ignores_roll():
    zero = torch.zeros(1, 3, dtype=F64)
    for degrees, tolerance in ((1.0, 1e-4), (30.0, 0.025)):
        tilt = torch.tensor([[math.radians(degrees), 0.0, 0.0]], dtype=F64)
        for roll in (0.0, 2.0):
            quat = quat_mul(quat_exp(tilt), quat_exp(torch.tensor([[0.0, 0.0, roll]], dtype=F64)))
            nav = NavState(zero[:, :1], quat, zero, zero, zero[:, :1], zero, zero)
            up = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64)
            assert float(attitude_miss(nav, Reference(up, zero))) == pytest.approx(math.radians(degrees) ** 2, rel=tolerance)


def test_costs_are_relative_to_what_the_servo_can_do():
    weights = CostWeights(tilt=2.0, rate=3.0, roll_rate=5.0, gimbal=7.0, gimbal_rate=11.0, drift=13.0, drift_velocity=17.0)
    env, _ = fresh(AscentTask(start="flight", weights=weights), envs=1)
    limit = math.radians(5.0)                                                       # and 100 deg/s, 1 degree per tick
    command, before = torch.tensor([[limit, 0.5 * limit]], dtype=F64), torch.tensor([[limit, 0.3 * limit]], dtype=F64)
    cost = env.task.action_cost(command, before)
    assert float(cost["gimbal"]) == pytest.approx(7.0 * 1.25) and float(cost["gimbal_rate"]) == pytest.approx(11.0)

    zero, up = torch.zeros(1, 3, dtype=F64), torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64)
    nav = NavState(zero[:, :1], up, zero + torch.tensor([1.0, 2.0, 3.0]), zero, zero[:, :1], zero + torch.tensor([1.0, 1.0, 9.0]), zero + torch.tensor([2.0, 0.0, 9.0]))
    cost = env.task.state_cost(nav, Reference(up, zero + torch.tensor([1.0, 0.0, 0.0])), torch.full((1,), 0.25, dtype=F64))
    assert {k: float(v) for k, v in cost.items()} == pytest.approx({"tilt": 0.5, "rate": 12.0, "roll_rate": 45.0, "drift": 52.0, "drift_velocity": 34.0})


def test_task_refuses_what_cannot_fly():
    with pytest.raises(ValueError, match="end as failures at 5"):
        Ascent(AscentTask(initial_tilt_deg=8.0, max_tilt_deg=5.0), atlas(), dt=0.01, randomization=NOMINAL)
    with pytest.raises(ValueError, match="mode 'pad'"):
        Ascent(AscentTask(start="pad"), atlas("landing"), dt=0.01, randomization=NOMINAL)
    heavy = training().vehicle.model_copy(deep=True)
    heavy.stages[0].parts[1].mass = 3.0
    with pytest.raises(ValueError, match="does not get off the pad"):
        Ascent(AscentTask(), compile_vehicle(heavy, launch=LaunchSpec(mode="pad")), dt=0.01, randomization=NOMINAL)
    with pytest.raises(ValueError, match="cannot stop the rocket"):
        Landing(LandingTask(altitude=(5, 40)), atlas("landing"), dt=0.01, randomization=NOMINAL)


# --- landing ----------------------------------------------------------------------------------------


def constant_thrust_lander(thrust: float) -> VehicleSpec:
    """Heavy, slender and with a motor that weighs nothing, so that mass is constant and drag hardly matters."""
    return VehicleSpec.model_validate({
        "name": "brick", "stages": [{
            "body": [{"type": "nose_cone", "length": 0.1, "diameter": 0.02}, {"type": "body_tube", "length": 0.9, "diameter": 0.02}],
            "measured": {"mass": 10.0, "cg": [0, 0, 0.5], "inertia": [1.0, 1.0, 0.01]},
            "motors": [{"motor": {"kind": "curve", "time": [0, 1e-4, 4.0, 4.0001], "thrust": [0, thrust, thrust, 0], "propellant_mass": 1e-6, "total_mass": 2e-6,
                                  "diameter": 0.018, "length": 0.1}, "gimbal": {"pivot": 0.05}}],
        }],
    })


def test_ignition_height_of_a_constant_thrust_motor_is_v2_over_2a():
    vehicle = compile_vehicle(constant_thrust_lander(250.0), EnvironmentSpec(gravity="constant"))
    facts = vehicle_facts(vehicle, dt=0.01)
    burn = landing_burn(vehicle, [0.0], facts, arrival=1.0, authority=0.0)
    fall = torch.tensor([5.0, 12.0, 20.0], dtype=F64)
    torch.testing.assert_close(IgnitionRule(burn, dt=0.01).height(fall)[:, 0], (fall**2 - 1.0) / (2 * (25.0 - G0)), rtol=3e-3, atol=0)
    assert burn.speeds[-1] == pytest.approx(4.0 * (25.0 - G0) + 1.0, rel=0.03) and burn.heights[-1] > 1e4, "too fast to stop: light it now"
    assert burn.centre == pytest.approx(0.5, abs=1e-3)
    weak = compile_vehicle(constant_thrust_lander(90.0), EnvironmentSpec())
    with pytest.raises(ValueError, match="too weak"):
        landing_burn(weak, [0.0], vehicle_facts(weak, dt=0.01), arrival=1.0, authority=0.0)


def test_nominal_rocket_lands_at_the_speed_aimed_for():
    """The ignition height comes from a one-dimensional model; the environment flies the full plant."""
    task = LandingTask(altitude=(7.0, 9.0), descent_speed=(8.0, 11.0), initial_tilt_deg=0.0, lateral_offset=0.0)
    env, _ = fresh(task, envs=6, randomization=NOMINAL)
    speed, done = torch.zeros(6, dtype=F64), torch.zeros(6, dtype=torch.bool)
    while not done.all():
        before = env.state
        step = env.step(torch.zeros(6, 2, dtype=F64))
        ended = (step.terminated | step.truncated) & ~done
        assert step.success[ended].all() and step.terminated[ended].all()
        speed[ended], done = -before.x[ended, 9], done | ended
    assert (before.t < 5.0).all()
    np.testing.assert_allclose(speed, 0.5 * task.touchdown_speed, atol=0.6)


def test_landing_is_judged_by_speed_and_tilt():
    env, s = fresh(LandingTask(), envs=4, randomization=NOMINAL)
    x = env.plant.layout.zeros(4, dtype=F64)
    x[:, 3], x[:, 6] = math.sin(math.radians(4.0)), math.cos(math.radians(4.0))     # tilted by 8 degrees
    x[1, 3], x[1, 6] = math.sin(math.radians(8.0)), math.cos(math.radians(8.0))     # by 16
    x[:, 9] = torch.tensor([-1.5, -1.5, -2.5, -1.5])
    x[:, S.POS] = quat_rotate(x[:, S.QUAT], s.cg)
    x[3, 2] += 0.1
    out = env.plant.evaluate(s.t, x, torch.zeros(4, 2, dtype=F64), s.ctx)
    miss = 4 * torch.sin(tilt_angle(x[:, S.QUAT])[:, 0] / 2) ** 2
    verdict = env.task.judge(s.t, x - 1e-6, out, s.ctx, miss)
    assert verdict.success.tolist() == [True, False, False, False], "soft and upright, tilted, too fast, still in the air"
    assert verdict.failed.tolist() == [False, True, True, False] and verdict.terminated.tolist() == [True, True, True, False]
    cost = env.task.arrival_cost(x, miss)
    assert cost[0] < cost[1] and cost[0] < cost[2]


# --- randomisation --------------------------------------------------------------------------------------


def test_randomisation_shrinks_to_nominal_but_corrections_and_gusts_do_not():
    spec = DispersionSpec(parameters={"thrust_scale": Dispersion(low=0.8, high=1.2), "ca_scale": Dispersion(distribution="fixed", low=1.3)})
    draw = lambda fraction: sample_episodes(spec, 2000, torch.Generator().manual_seed(0), fraction=fraction, dtype=F64)  # noqa: E731
    full, tenth, none = draw(1.0), draw(0.1), draw(0.0)
    assert 0.8 < full.thrust_scale.min() < 0.802 and 1.198 < full.thrust_scale.max() < 1.2
    torch.testing.assert_close(tenth.thrust_scale - 1.0, 0.1 * (full.thrust_scale - 1.0))
    torch.testing.assert_close(none.thrust_scale, torch.ones_like(none.thrust_scale))
    for ep in (full, tenth, none):
        assert (ep.ca_scale == 1.3).all() and ep.gust_seed.unique().numel() > 1900
    untouched = EpisodeParams.nominal(2000, dtype=F64).replace(thrust_scale=full.thrust_scale, ca_scale=1.3, gust_seed=full.gust_seed)
    torch.testing.assert_close(full.data, untouched.data)


def test_randomisation_grows_from_the_rocket_that_a_calibration_has_found():
    spec = DispersionSpec(parameters={"thrust_scale": Dispersion(low=0.90, high=0.94, nominal=0.92)})
    tenth, none = (sample_episodes(spec, 500, torch.Generator().manual_seed(0), fraction=fraction, dtype=F64).thrust_scale for fraction in (0.1, 0.0))
    torch.testing.assert_close(none, torch.full_like(none, 0.92))
    assert 0.918 < tenth.min() < 0.9181 and 0.9219 < tenth.max() < 0.922


def test_upper_end_of_a_spread():
    spec = DispersionSpec(parameters={"burn_time_scale": Dispersion(low=0.9, high=1.1), "ignition_delay": Dispersion(distribution="normal", low=0.0, high=0.2)})
    assert largest(spec, "burn_time_scale") == 1.1 and largest(spec, "ignition_delay") == pytest.approx(0.25)
    assert largest(spec, "ca_scale") == 1.0 and largest(DispersionSpec(enabled=False), "ignition_delay") == 0.0


def test_ramp():
    assert [ramp(i, 4) for i in (0, 1, 4, 9)] == [0.0, 0.25, 1.0, 1.0] and ramp(0, 0) == 1.0


def test_vehicle_is_found_by_name(root):
    spec = training()
    spec = spec.model_copy(update={"vehicle": "atlas"})
    assert build_vehicle(spec, root / "configs" / "training").plant.guide is not None
    with pytest.raises(FileNotFoundError, match="no vehicle file 'nothing'"):
        build_vehicle(spec.model_copy(update={"vehicle": "nothing"}), root / "configs")
