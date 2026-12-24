"""The copies against a plain simulation, the plans against another optimiser, and what they do for the Atlas."""

import copy
import math
from dataclasses import replace

import numpy as np
import pytest
import scipy.optimize
import torch
from control.flying import DT, F64, atlas, atlas_spec, loop_of, nominal
from control.test_mpc import UPSETS, lean, other_atlas, recover, windy

from ember_sim.control.analysis import linearize_loop
from ember_sim.control.base import Controller, NavState, Reference
from ember_sim.control.factory import build_controller
from ember_sim.control.linearize import rows, vertical_flight
from ember_sim.control.lqr import LqrController
from ember_sim.control.mpc import MpcController
from ember_sim.control.mppi import MppiController, Situation, _regrouped
from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import quat_exp
from ember_sim.core.state import S
from ember_sim.dynamics import compiled
from ember_sim.sim.vehicle import Vehicle, compile_vehicle
from ember_sim.spec import EnvironmentSpec, Gust, LaunchSpec, Turbulence, Wind
from ember_sim.spec.control import LqrSpec, MpcSpec, MppiSpec

START = 1.2         # s after launch, where most tests begin


@pytest.fixture(scope="module")
def slow() -> Vehicle:
    """The Atlas with a servo that turns the nozzle by no more than 20 deg/s."""
    return atlas(spec=atlas_spec(rate_limit_deg_s=20.0))


@pytest.fixture(scope="module")
def controller(slow) -> MppiController:
    return MppiController.from_spec(MppiSpec(samples=64), slow, dt=DT)


def leaning(vehicle: Vehicle, tilt_deg: list[float], time: float = START) -> tuple[NavState, Reference]:
    """Rockets of the nominal climb that lean over by ``tilt_deg`` about body x."""
    x = vertical_flight(vehicle, [time]).state.expand(len(tilt_deg), -1)
    zero = torch.zeros(len(tilt_deg), 3, dtype=F64)
    turn = zero.clone()
    turn[:, 0] = torch.deg2rad(torch.tensor(tilt_deg, dtype=F64))
    nav = NavState(zero[:, :1] + time, quat_exp(turn), zero, zero, x[:, 2:3], x[:, S.VEL], x[:, S.POS])
    return nav, Reference(quat_exp(zero), zero)


def situation(controller: MppiController, nav: NavState, ref: Reference) -> Situation:
    """At rest, with nothing under way and no misalignment."""
    servo = torch.zeros(len(nav.time), controller.observer.servo.memory_size, dtype=F64)
    return controller.rollouts.assess(nav, ref, servo, servo[:, :2])


# --- the copies ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("substeps, tolerance", [(1, 1e-9), (5, 0.01)])
def test_copies_cost_what_a_plain_simulation_says(slow, controller, substeps, tolerance):
    """One copy, step by step, with the plant as it is and the flight computer written out in numpy. Smaller steps show
    what the long ones cost in accuracy."""
    nav, ref = leaning(slow, [6.0])
    now, rollouts, plant = situation(controller, nav, ref), controller.rollouts, slow.plant
    push = 0.02 * torch.sin(torch.arange(rollouts.steps + 1, dtype=F64)[:, None] * torch.tensor([[0.3, 0.5]], dtype=F64))

    ctx = rows(vertical_flight(slow, [START]).ctx, [0]).replace(ep=nominal(1, wind_scale=0.0, turbulence_scale=0.0))
    x, t, before, total, h, limit = now.x, nav.time, np.zeros(2), 0.0, rollouts.step, math.radians(5.0)
    for k in range(rollouts.steps + 1):
        to_world = rotation_matrix(*x[0, S.QUAT].tolist())
        axis = to_world.T @ np.cross([0.0, 0.0, 1.0], to_world[:, 2])      # about which the nose has left the vertical, in body axes
        tilt = axis[:2] / np.linalg.norm(axis) * 2.0 * math.sin(0.5 * math.acos(to_world[2, 2]))
        rate, nozzle, swing = (x[0, part].numpy()[:2] for part in (S.OMEGA, S.GIMBAL, S.GIMBAL_RATE))
        z = np.concatenate([tilt, rate, nozzle, swing, before])
        if k == rollouts.steps:
            total += z @ rollouts.after(t).reshape(10, 10).numpy() @ z
            break
        regulated = np.clip(-rollouts.gain(t).reshape(2, 10).numpy() @ z, -limit, limit)
        command = np.clip(regulated + push[k].numpy(), -limit, limit)
        total += h * np.sum(np.square([tilt / math.radians(2.0), rate / math.radians(30.0), command / math.radians(3.0)]))
        arriving = torch.as_tensor(0.6 * command + 0.4 * before)[None]     # the delay is 12 of the 30 ms
        for _ in range(substeps):
            x, t = rk4_step(lambda time, state: plant(time, state, arriving, ctx), t, x, h / substeps), t + h / substeps
        before = command
    assert rollouts(now, push[None, None]).item() == pytest.approx(total, rel=tolerance)


def rotation_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def test_copies_know_nothing_of_the_weather(slow, controller):
    """Wind, gusts and turbulence would be there for them to see in the simulator, but no flight computer knows them."""
    air = EnvironmentSpec(wind=Wind(model="power_law", speed=6.0), gusts=[Gust(altitude=5.0, speed=9.0)], turbulence=Turbulence(model="dryden", sigma=2.0))
    stormy = compile_vehicle(atlas_spec(rate_limit_deg_s=20.0), air, LaunchSpec(mode="pad"))
    now, pushes = situation(controller, *leaning(slow, [6.0])), controller.basis @ controller.noise[None, :20]
    others = copy.deepcopy(controller.rollouts)         # the regulator is designed for a drifting rocket, so only the plant
    others.plant = MppiController.from_spec(MppiSpec(samples=8), stormy, dt=DT).rollouts.plant
    np.testing.assert_allclose(others(now, pushes), controller.rollouts(now, pushes), rtol=1e-9)
    assert stormy.plant.environment.gusts is not None and stormy.plant.guide is not None, "the vehicle itself must stay as it was"


def test_a_zero_that_the_vehicle_file_knows_of_counts_once():
    """The observer finds all of it, because its linear model has none, and the plant of the copies has it already."""
    zero, travel = torch.deg2rad(torch.tensor([[0.5, -1.0]], dtype=F64)), torch.tensor([[1.1, 0.9]], dtype=F64)
    plain, off = (MppiController.from_spec(MppiSpec(samples=8), atlas(spec=atlas_spec(**linkage)), dt=DT)
                  for linkage in ({}, {"zero_deg": (0.5, -1.0), "travel": (1.1, 0.9)}))
    now, arriving = situation(plain, *leaning(atlas(), [6.0])), torch.tensor([[0.02, -0.01]], dtype=F64)
    there = now.x.clone()
    there[:, S.GIMBAL] = zero
    rate = off.rollouts.next_rate(replace(now, misaligned=zero / travel), arriving)
    np.testing.assert_allclose(rate, plain.rollouts.next_rate(replace(now, x=there), zero + travel * arriving), rtol=1e-9)


@pytest.mark.parametrize("delay, fine, coarse, shares", [
    (0.012, 0.01, 0.03, [[10 / 12], [2 / 12]]),
    (0.02, 0.01, 0.01, [[1, 0], [0, 1]]),
    (0.05, 0.02, 0.03, [[2 / 3, 0], [1 / 3, 0.5], [0, 0.5]]),
    (0.0, 0.01, 0.03, np.zeros((0, 0))),
])
def test_commands_under_way_are_regrouped_by_the_time_they_act(delay, fine, coarse, shares):
    np.testing.assert_allclose(_regrouped(delay, fine, coarse), shares, atol=1e-12)


# --- the plan --------------------------------------------------------------------------------------------


def test_plans_get_as_cheap_as_another_optimiser_makes_them(slow, controller):
    """Differential evolution on the same cost, with ten times as many copies."""
    nav, ref = leaning(slow, [9.0])
    now, limit = situation(controller, nav, ref), math.radians(5.0)
    knots = controller.basis.shape[1]
    cost = lambda plans: controller.rollouts(now, controller.basis @ plans[None])[0]  # noqa: E731
    rival = scipy.optimize.differential_evolution(
        lambda flat: cost(torch.as_tensor(flat.T.copy()).unflatten(-1, (knots, 2))).numpy(), [(-2 * limit, 2 * limit)] * 2 * knots,
        maxiter=120, popsize=10, vectorized=True, updating="deferred", polish=False, seed=0, tol=0.0)
    plan, costs = torch.zeros(1, knots, 2, dtype=F64), []
    for _ in range(25):
        costs.append(cost(plan).item())
        plan = controller._improved(now, plan, [])
    assert costs[-1] < 0.3 * costs[0] and costs[-1] < 1.05 * rival.fun


def test_in_ordinary_flight_it_is_the_regulator(slow, controller):
    """Half a degree of tilt. The planner with the same step has the same cost and the same model."""
    nav, ref = leaning(slow, [0.5])
    nav.omega[:, 1] = 0.01
    planner = MpcController.from_spec(MpcSpec(horizon=20, dt=0.03), slow, dt=DT)
    command, memory = controller(nav, ref, controller.initial_memory(1, dtype=F64))
    expected, _ = planner(nav, ref, planner.initial_memory(1, dtype=F64))
    np.testing.assert_allclose(command, expected, atol=1e-4)
    assert not memory[:, controller.observer.memory_size:].any(), "no plan is worth following"


def test_every_rocket_has_its_own_plan(slow, controller):
    nav, ref = leaning(slow, [9.0, 0.3, -5.0])
    nav.time = nav.time + torch.tensor([[0.0], [0.5], [1.0]], dtype=F64)
    memory = controller.initial_memory(3, dtype=F64)
    for _ in range(3):
        command, memory = controller(nav, ref, memory)
    plans = memory[:, controller.observer.memory_size:]
    assert plans[0].any() and not plans[1].any() and plans[2].any()
    for i in range(3):
        alone = controller.initial_memory(1, dtype=F64)
        for _ in range(3):
            single, alone = controller(rows(nav, [i]), rows(ref, [i]), alone)
        np.testing.assert_allclose(single[0], command[i], atol=1e-9)
        np.testing.assert_allclose(alone[0], memory[i], atol=1e-9)


class Constant(Controller):
    def __init__(self, dx: float, dy: float):
        super().__init__()
        self.command = dx, dy

    def forward(self, nav, ref, memory):
        return nav.omega.new_tensor([self.command]).expand(len(nav.omega), 2), memory


def test_a_baseline_is_followed_only_where_it_helps(slow):
    """The rocket is on its way back and the slow nozzle has to turn over now, but the regulator would still push. Without
    variations of its own, the controller has only the word of the baseline for that."""
    timid, full = MppiSpec(samples=8, noise_deg=1e-6), math.radians(5.0)
    nav, ref = leaning(slow, [6.0])
    nav.omega = torch.tensor([[math.radians(-10.0), 0.0, 0.0]], dtype=F64)

    def command(baseline: Controller | None) -> float:
        c = MppiController.from_spec(timid, slow, dt=DT, baseline=baseline)
        memory = c.initial_memory(1, dtype=F64)
        memory[:, [1, 5, 7]] = math.radians(-2.0)       # nozzle, and the commands under way
        return math.degrees(c(nav, ref, memory)[0][0, 1])

    assert command(None) == pytest.approx(-3.27, abs=0.05)
    assert command(Constant(0.0, full)) == pytest.approx(5.0, abs=0.01)
    assert command(Constant(0.0, -full)) == pytest.approx(command(None), abs=1e-6)
    late = Constant(0.0, 0.0)
    late.dt = 0.02
    with pytest.raises(ValueError, match="designed for 50 Hz, but the flight computer runs at 100 Hz"):
        command(late)


# --- the machinery ------------------------------------------------------------------------------------------


def test_it_flies_without_a_compiler_and_in_single_precision(slow, monkeypatch, tmp_path):
    spec = MppiSpec(samples=16, horizon=10)
    nav, ref = leaning(slow, [2.5, 6.0])
    native = MppiController.from_spec(spec, slow, dt=DT)
    command, memory = native(nav, ref, native.initial_memory(2, dtype=F64))
    assert command.abs().max() < math.radians(4.5) and memory[1, native.observer.memory_size:].any(), "off the stops, and one with a plan"

    single = copy.deepcopy(native).to(torch.float32)
    to = lambda v: type(v)(**{k: t.float() for k, t in v.__dict__.items()})  # noqa: E731
    result = single(to(nav), to(ref), single.initial_memory(2, dtype=torch.float32))
    for found, expected in zip(result, (command, memory)):
        assert found.dtype == torch.float32
        np.testing.assert_allclose(found, expected, atol=1e-4)

    def nothing(*args, **kwargs):
        raise OSError("no compiler here")

    monkeypatch.setattr(compiled, "_compile", nothing)
    monkeypatch.setattr(compiled, "default_cache_dir", lambda: tmp_path)
    eager = MppiController.from_spec(spec, slow, dt=DT)
    with pytest.warns(RuntimeWarning, match="native code"):
        result = eager(nav, ref, eager.initial_memory(2, dtype=F64))
    for found, expected in zip(result, (command, memory)):
        np.testing.assert_allclose(found, expected, atol=1e-9)


class Eager:
    """What the controller uses of a compiled plant, without compiling anything."""

    def __init__(self, plant, *, background):
        self.plant = plant

    def run(self, function, inputs, u, ctx, **structure):
        inputs = [v if isinstance(v, torch.Tensor) else u.new_full((len(u), 1), v) for v in inputs]
        return function(lambda t, x: self.plant(t, x, u, ctx), *inputs, **structure)

    def step(self, t, x, u, ctx, dt):
        return rk4_step(lambda time, state: self.plant(time, state, u, ctx), t, x, dt)


@pytest.mark.parametrize("what", ["first order", "no slew limit", "no delay", "wheel"])
def test_other_rockets_are_steered_too(what, monkeypatch):
    """From the factory, at another control rate and in single precision."""
    monkeypatch.setattr("ember_sim.control.mppi.CompiledPlant", Eager)
    vehicle = atlas(spec=other_atlas(what)).to(torch.float32)
    controller = build_controller(MppiSpec(samples=8, horizon=2), vehicle, dt=0.02)
    nav, ref = (type(v)(**{k: t.float() for k, t in v.__dict__.items()}) for v in leaning(atlas(), [1.0, 17.0], 1.0))
    command, memory = controller(nav, ref, controller.initial_memory(2, dtype=torch.float32))
    assert command.dtype == torch.float32 and command.shape == (2, vehicle.plant.controls.dim) and memory.shape == (2, controller.memory_size)
    assert -math.radians(3.0) < command[0, 1] < -0.015 and command[1, 1] == pytest.approx(-math.radians(5.0)), "back, and with all it has"
    assert command[:, 0].abs().max() < 1e-4 and not command[:, 2:].any()


def test_gradients_are_those_of_the_regulator(slow, controller):
    nav, ref = leaning(slow, [1.0, 9.0])
    nav.quat.requires_grad_()
    command, memory = controller(nav, ref, controller.initial_memory(2, dtype=F64))
    slope, = torch.autograd.grad(command[0].sum(), nav.quat, retain_graph=True)
    assert torch.isfinite(slope).all() and slope[0].abs().sum() > 0.5
    assert torch.isfinite(torch.autograd.grad(memory.sum() + command.sum(), nav.quat)[0]).all()


# --- in flight -------------------------------------------------------------------------------------------------


def test_a_slow_servo_and_a_large_tilt_are_where_it_beats_the_planner(slow, controller):
    planner = MpcController.from_spec(MpcSpec(), slow, dt=DT)
    sampled, planned = (recover(slow, c, [12.0], START, 1.1)[:, 0] for c in (controller, planner))
    rms = lambda tilt: np.sqrt((tilt**2).mean())  # noqa: E731
    assert rms(sampled) < 0.95 * rms(planned) and sampled[-1] < 0.5 < planned[-1]


def test_small_motions_know_only_the_regulator():
    """So the loop can be analysed like any other, and has the margins of the planner."""
    vehicle = atlas()
    sampling, planning = (
        linearize_loop(vehicle, loop_of(vehicle, build_controller(spec, vehicle, dt=DT), "mahony"), np.array([0.8, 2.8]))
        for spec in (MppiSpec(samples=8, horizon=6), MpcSpec(horizon=20, dt=0.03)))
    for i in range(2):
        found, expected = sampling.round_trip(i).scalars(), planning.round_trip(i).scalars()
        assert found["stable"] and found["disc_margin"] == pytest.approx(expected["disc_margin"], rel=0.05) and expected["disc_margin"] > 0.45


def test_disturbances_leave_no_tilt():
    """A crooked linkage, a crooked motor, and wind, of which more is left than by the planner over a longer horizon."""
    vehicle = windy()
    planned, regulated = (lean(vehicle, kind.from_spec(spec, vehicle, dt=DT), **UPSETS) for kind, spec in (
        (MppiController, MppiSpec(samples=8, horizon=6)), (LqrController, LqrSpec(integral_max_deg_s=0.0))))
    assert planned[:2].max() < 0.1 and planned[2] < 0.45 * regulated[2]
