"""The control loop as it is built for a vehicle, up to flying the Atlas with it."""

import copy
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from estimation.boosts import sensor_errors

from ember_sim.control.base import Controller
from ember_sim.control.guidance import AttitudeProfile, HoldLaunchAttitude, ReturnToPad
from ember_sim.control.guidance_base import HoldVertical
from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import quat_error, tilt_angle
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.estimation.base import TruthEstimator
from ember_sim.estimation.ekf import EkfEstimator
from ember_sim.estimation.mahony import MahonyEstimator
from ember_sim.estimation.noisy import NoisyEstimator
from ember_sim.sensors.avionics import AvionicsSensors
from ember_sim.sensors.base import IdealSensors
from ember_sim.sim.assemble import build_loop
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import EnvironmentSpec, EstimatorSpec, GuidanceSpec, LaunchSpec, VehicleSpec, Wind

F64 = torch.float64
ESTIMATORS = {"truth": TruthEstimator, "noisy": NoisyEstimator, "mahony": MahonyEstimator, "ekf": EkfEstimator}


class Pd(Controller):
    """dx torques about -y and dy about +x, so a tilt that needs the torque (x, y) takes the nozzle to (-y, x)."""

    def forward(self, nav, ref, memory):
        torque = 0.9 * 2 * quat_error(nav.quat, ref.quat)[:, :2] - 0.25 * (nav.omega - ref.omega)[:, :2]
        return torch.stack([-torque[:, 1], torque[:, 0]], dim=-1), memory


@pytest.fixture(scope="module")
def atlas():
    file = Path(__file__).resolve().parents[2] / "configs" / "vehicles" / "atlas.yaml"
    windy = EnvironmentSpec(wind=Wind(model="power_law", speed=4.0))
    return compile_vehicle(VehicleSpec.from_yaml(file), windy, LaunchSpec(mode="pad"))


def loop_for(vehicle, estimator="truth", guidance=None, controller=None, **kw):
    spec = estimator if isinstance(estimator, EstimatorSpec) else EstimatorSpec(type=estimator)
    return build_loop(vehicle, estimator=spec, guidance=guidance or GuidanceSpec(), controller=controller, **kw)


def fly(vehicle, loop, ep, ticks, *, lit=0.0, seed=None):
    """Closed loop from the pad, with the motor lit at time ``lit``. The thrust of the F15 exceeds the weight after 0.16 s.

    Yields time, state, what the filter says, command and loop memory of every tick.
    """
    plant, b, like = vehicle.plant, ep.batch, dict(dtype=ep.data.dtype)
    ctx = plant.context(ep, ignite=True)
    ctx = ctx.replace(t_ignite=ctx.t_ignite + lit)
    x, t, u = plant.launch_state(ctx), torch.zeros(b, 1, **like), torch.zeros(b, 2, **like)
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    memory = loop.initial_memory(t, plant.evaluate(t, x, u, ctx), x, ctx)
    for _ in range(ticks):
        out = plant.evaluate(t, x, u, ctx)
        held = plant.guide.travel(x[:, S.POS], out.mass.cg, ep) < 1e-5
        ctx = ctx.replace(on_rail=ctx.on_rail * held)
        u, nav, _, memory = loop.tick(t, out, x, ctx, memory, g)
        yield t, x, nav, u, memory
        x = rk4_step(lambda tt, xx, u=u, ctx=ctx: plant(tt, xx, u, ctx), t, x, loop.dt)
        t = t + loop.dt


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_sensors_match_the_estimator(atlas, kind):
    loop = loop_for(atlas, kind)
    assert type(loop.estimator) is ESTIMATORS[kind]
    assert type(loop.sensors) is (IdealSensors if kind == "truth" else AvionicsSensors)
    assert loop.dt == pytest.approx(0.01) and loop.chain.delay == pytest.approx(0.012)
    if kind != "truth":
        assert float(loop.sensors.imu.position[0, 2]) == pytest.approx(0.51)
    assert loop_for(atlas, kind, dt=0.005).chain.dt == 0.005


@pytest.mark.parametrize("spec, kind", [
    (GuidanceSpec(), HoldVertical), (GuidanceSpec(type="launch_attitude"), HoldLaunchAttitude), (GuidanceSpec(type="return_to_pad"), ReturnToPad),
    (GuidanceSpec(type="attitude_profile", profile=[{"time": 1.0, "tilt_deg": 5.0}]), AttitudeProfile)])
def test_every_guidance_type(atlas, spec, kind):
    assert type(loop_for(atlas, "ekf", spec).guidance) is kind


def test_the_avionics_ride_in_the_uppermost_stage(atlas):
    """Its station counts from the aft end of that stage, which a booster lifts off the origin of the body frame."""
    stack = copy.copy(atlas)
    first = atlas.configurations[0]
    stack.configurations = [replace(first, built=replace(first.built, stage_offsets=[0.7, 0.0]))]
    assert float(loop_for(stack, "noisy").sensors.imu.position[0, 2]) == pytest.approx(0.7 + 0.51)


def test_combinations_that_cannot_work_are_refused(atlas):
    with pytest.raises(ValueError, match="'ekf'"):
        loop_for(atlas, "mahony", GuidanceSpec(type="return_to_pad"))
    with pytest.raises(ValueError, match="estimator.rate"):
        loop_for(atlas, EstimatorSpec(type="mahony", rate=50.0))
    assert loop_for(atlas, EstimatorSpec(type="mahony", rate=1000.0)).estimator.steps == 10


def test_the_launch_attitude_is_what_the_filter_believed(atlas):
    """Holding it must not steer out the alignment error, which the flight computer cannot know."""
    ep = EpisodeParams.nominal(1, dtype=F64).replace(accel_bias=[0.2, 0.0, 0.0], launch_tilt=[0.0, 0.05])
    ctx = atlas.plant.context(ep, ignite=True)
    x, t = atlas.plant.launch_state(ctx), torch.zeros(1, 1, dtype=F64)
    out = atlas.plant.evaluate(t, x, torch.zeros(1, 2, dtype=F64), ctx)
    loop = loop_for(atlas, "ekf", GuidanceSpec(type="launch_attitude"))
    memory = loop.initial_memory(t, out, x, ctx)
    assert float(2 * quat_error(memory.launch_quat, x[:, S.QUAT])[0, :3].norm()) == pytest.approx(0.2 / 9.80, rel=0.01)
    nav, ref, _ = loop.observe(t, out, x, ctx, memory)
    np.testing.assert_allclose(quat_error(nav.quat, ref.quat)[0, :3], 0.0, atol=1e-9)


def test_with_perfect_sensors_every_estimator_flies_the_same(atlas):
    """No errors, no noise: what is left are converter steps and the lag of the low-pass."""
    ep, ends = EpisodeParams.nominal(2, dtype=F64).replace(launch_tilt=torch.tensor([[0.04, 0.0], [0.0, -0.03]], dtype=F64)), {}
    for kind in ESTIMATORS:
        for _, x, nav, u, _ in fly(atlas, loop_for(atlas, kind, controller=Pd()), ep, 18, lit=-0.14):
            pass
        ends[kind] = torch.cat([x[:, S.QUAT], nav.quat, u], dim=-1)
    for kind in ("noisy", "mahony", "ekf"):
        torch.testing.assert_close(ends[kind], ends["truth"], rtol=0, atol=1e-3)
    assert ends["truth"][:, -2:].abs().max() > 5e-3, "the controller should be at work"


@pytest.mark.parametrize("kind", ["mahony", "ekf"])
def test_gradients_run_through_the_whole_loop(atlas, kind):
    """From the errors of the sensors through filter, controller, servo and thrust to the motion of the rocket."""
    data = EpisodeParams.nominal(2, dtype=torch.float32).replace(launch_tilt=0.03).data.requires_grad_(True)
    vehicle = copy.deepcopy(atlas).to(torch.float32)
    loop = loop_for(vehicle, kind, controller=Pd())
    *_, (_, x, _, u, memory) = fly(vehicle, loop, EpisodeParams(data), 12, lit=-0.15, seed=0)
    assert x.dtype == u.dtype == memory.estimator.dtype == memory.sensors.dtype == torch.float32
    x[:, S.OMEGA].square().sum().backward()
    assert torch.isfinite(data.grad).all()
    grad = EpisodeParams(data.grad)
    for name in ("gyro_bias", "accel_bias", "imu_misalign"):
        assert getattr(grad, name)[:, :2].abs().min() > 0, name


def test_the_rocket_stands_still_until_liftoff_in_single_precision(atlas):
    """Training flies in float32. A pad that gives way by rounding errors lets the rocket fall into the ground."""
    vehicle = copy.deepcopy(atlas).to(torch.float32)
    ep = EpisodeParams.nominal(3, dtype=torch.float32).replace(launch_tilt=torch.tensor([[0.0, 0.0], [0.03, 0.02], [-0.01, 0.03]]))
    states = [x for _, x, *_ in fly(vehicle, loop_for(vehicle, "ekf", controller=Pd()), ep, 8)]
    for block in (S.POS, S.VEL):
        torch.testing.assert_close(states[-1][:, block], states[0][:, block], rtol=0, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["noisy", "mahony", "ekf"])
def test_atlas_stays_upright_through_the_burn(atlas, kind):
    """Unstable airframe, 4 m/s of wind, sensor errors over their usual ranges, tilts of the pad up to one degree."""
    b = 24
    tilt = 0.0175 * (2 * torch.rand(b, 2, generator=torch.Generator().manual_seed(1), dtype=F64) - 1)
    ep, worst = sensor_errors(b, 2).replace(launch_tilt=tilt), 0.0
    for t, x, nav, _, _ in fly(atlas, loop_for(atlas, kind, controller=Pd()), ep, 340, seed=3):
        worst = max(worst, math.degrees(float(tilt_angle(x[:, S.QUAT]).max())))
    assert float(x[:, 2].min()) > 40.0
    assert worst < 5.0
    if kind != "noisy":
        off = 2 * quat_error(nav.quat, x[:, S.QUAT])[:, :2].norm(dim=-1)
        assert math.degrees(float(off.max())) < 4.0
    climb = (nav.velocity[:, 2] - x[:, 9]).abs().max()
    assert float(climb) < {"noisy": 1e-9, "mahony": 7.0, "ekf": 0.6}[kind]
