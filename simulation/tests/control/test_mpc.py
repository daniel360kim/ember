"""The planner against an exact solver and the regulator it contains, and on the Atlas against both."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg
import scipy.optimize
import torch
from control.flying import DT, F64, atlas, atlas_spec, fly, loop_of, nominal

from ember_sim.control.analysis import linearize_loop
from ember_sim.control.base import Controller, NavState, Reference
from ember_sim.control.factory import build_controller
from ember_sim.control.linearize import burn_model, displaced, nozzle_delay, rows, steered_window, vertical_flight
from ember_sim.control.lqr import LqrController
from ember_sim.control.mpc import BURN_KNOTS, MpcController, PlanningProblem, planning_problem, release_time, tick_model, within_limits
from ember_sim.core.math3d import body_axis_w, quat_exp, tilt_angle
from ember_sim.core.state import S
from ember_sim.dynamics.compiled import CompiledPlant
from ember_sim.sim.vehicle import Vehicle, compile_vehicle
from ember_sim.spec import EnvironmentSpec, LaunchSpec, PhysicsOptions, ReactionWheel, VehicleSpec, Wind
from ember_sim.spec.control import LqrSpec, MpcSpec

SLEWS = [100.0, 40.0, 20.0]     # deg/s: the servo of the Atlas, a slow one and a very slow one


@pytest.fixture(scope="module")
def vehicles() -> dict[float, Vehicle]:
    return {slew: atlas(spec=atlas_spec(rate_limit_deg_s=slew)) for slew in SLEWS}


@pytest.fixture(scope="module")
def controllers(vehicles) -> dict[float, MpcController]:
    return {slew: MpcController.from_spec(MpcSpec(), vehicle, dt=DT) for slew, vehicle in vehicles.items()}


# --- the solver ---------------------------------------------------------------------------------------


def cheapest(problem: PlanningProblem, i: int, z: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The best plan within the limits, exactly, by an active-set method: least-distance programming with
    non-negative least squares (Lawson and Hanson, "Solving Least Squares Problems", chapter 23)."""
    root = np.linalg.cholesky(problem.h[i])
    best = -np.linalg.solve(problem.h[i], problem.f[i] @ z)
    y = problem.a[i] @ best + problem.c[i] @ z
    turned = scipy.linalg.solve_triangular(root, problem.a[i].T, lower=True).T      # for plans best + root'^-1 w
    sides, bounds = np.vstack([turned, -turned]), np.concatenate([low - y, y - high])
    size = np.linalg.norm(sides, axis=1)
    system, goal = np.vstack([(sides / size[:, None]).T, bounds / size]), np.append(np.zeros(len(root)), 1.0)
    rest = system @ scipy.optimize.nnls(system, goal, maxiter=10000)[0] - goal
    plan = best + scipy.linalg.solve_triangular(root.T, -rest[:-1] / rest[-1])
    reached = problem.a[i] @ plan + problem.c[i] @ z
    assert (reached > low - 1e-8).all() and (reached < high + 1e-8).all()
    return plan


def test_solver_finds_the_cheapest_plan_of_random_programs():
    rng = np.random.default_rng(0)
    count, k, m, n = 12, 10, 16, 3
    root = rng.normal(size=(count, k, k))
    problem = PlanningProblem(
        time=np.arange(count), h=root @ root.transpose(0, 2, 1) + 0.1 * np.eye(k), f=5.0 * rng.normal(size=(count, k, n)),
        a=rng.normal(size=(count, m, k)), c=rng.normal(size=(count, m, n)), weight=1.0)
    z = rng.normal(size=(count, n, 1))
    possible = (problem.a @ rng.normal(size=(count, k, 1)) + problem.c @ z)[..., 0]
    low, high = possible - rng.exponential(size=possible.shape), possible + rng.exponential(size=possible.shape)
    unlimited = (problem.unlimited() @ z)[..., 0]
    response = problem.response(rng.uniform(1.0, 10.0, m)).transpose(0, 2, 1)
    found = within_limits(*map(torch.as_tensor, (unlimited, response, low, high)), 4000)
    exact = np.array([problem.a[i] @ cheapest(problem, i, z[i, :, 0], low[i], high[i]) + problem.c[i] @ z[i, :, 0] for i in range(count)])
    touching = np.isclose(exact, low) | np.isclose(exact, high)
    assert touching.any(axis=1).all() and 0.2 < touching.mean() < 0.6
    np.testing.assert_allclose(found, exact, atol=1e-6)


def in_trouble(controller: MpcController, count: int, seed: int = 1) -> tuple[NavState, Reference, torch.Tensor]:
    """Random states of the rocket and of the controller's memory as in the middle of a manoeuvre."""
    rng = np.random.default_rng(seed)
    within = lambda size, width: torch.as_tensor(np.radians(rng.uniform(-size, size, (count, width))))  # noqa: E731
    servo, memory = controller.observer.servo.memory_size, controller.initial_memory(count, dtype=F64)
    memory[:, :2] = within(5.0, 2)
    memory[:, 4:servo] = memory[:, :2].repeat(1, 2) + within(0.5, 4)
    memory[:, servo:servo + 2] = within(2.0, 2)      # misalignment
    tilt, rate = (torch.nn.functional.pad(within(size, 2), (0, 1)) for size in (8.0, 50.0))
    zero = torch.zeros(count, 3, dtype=F64)
    time = torch.as_tensor(rng.choice(controller.unlimited.axis.x.numpy(), (count, 1)))
    return NavState(time, quat_exp(tilt), rate, zero, zero[:, :1], zero, zero), Reference(quat_exp(zero), zero), memory


@pytest.mark.parametrize("slew", SLEWS)
def test_first_command_is_that_of_the_cheapest_plan(vehicles, controllers, slew):
    """With the default number of iterations, from wild states of the Atlas. For its own servo the command of the
    regulator, cut off at the limits, is nearly as good. For slow servos it is not."""
    vehicle, controller = vehicles[slew], controllers[slew]
    observer, instants, delay = controller.observer, controller.unlimited.axis.x.numpy(), nozzle_delay(vehicle)
    steps = tick_model(burn_model(vehicle, BURN_KNOTS), delay, DT, beyond=50)
    problem = planning_problem(steps, MpcSpec(), np.searchsorted(steps.time, instants - 1e-6), hold=2, delay=delay, leads=True)
    nav, ref, memory = in_trouble(controller, 40)
    command, _ = controller(nav, ref, memory)
    state, misaligned = observer(nav, ref, memory)
    middle, i = misaligned @ controller.moved, np.searchsorted(instants, nav.time[:, 0].numpy())
    low, high = (middle - controller.span).numpy(), (middle + controller.span).numpy()
    plans = np.array([cheapest(problem, *row) for row in zip(i, state.numpy(), low, high)])
    off = lambda found: np.degrees(np.abs((found + misaligned).numpy() - plans[:, :2]).max(axis=1))  # noqa: E731
    cut_off = controller._first(torch.as_tensor(np.einsum("bmn,bn->bm", problem.unlimited()[i], state.numpy())), misaligned)
    assert np.percentile(off(command), 90) < 0.07 and off(command).max() < 0.15
    assert off(cut_off).max() < 0.3 if slew == 100.0 else off(cut_off).max() > 1.5


# --- the plan ------------------------------------------------------------------------------------------


def test_without_a_limit_in_the_way_it_is_the_regulator(vehicles):
    """The same cost, commands for one tick each, and nothing to compensate. The gains are interpolated between
    different instants, so away from ignition, where they change fast."""
    vehicle = vehicles[100.0]
    planner = MpcController.from_spec(MpcSpec(dt=DT), vehicle, dt=DT)
    regulator = LqrController.from_spec(LqrSpec(integral_max_deg_s=0.0), vehicle, dt=DT)
    nav, ref, memory = in_trouble(planner, 50)
    small = lambda v: 0.02 * v  # noqa: E731
    memory = small(memory)
    memory[:, 8:] = 0.0
    nav = nav.replace(time=nav.time.clamp_min(0.8), quat=quat_exp(small(2.0 * nav.quat[:, :3])), omega=small(nav.omega))
    command, _ = planner(nav, ref, memory)
    expected, _ = regulator(nav, ref, torch.cat([torch.zeros_like(memory[:, :2]), memory[:, :8]], dim=-1))
    assert 0.002 < expected.abs().max() < 0.02
    np.testing.assert_allclose(command, expected, atol=0.02 * expected.abs().max().item())


def test_a_servo_can_follow_a_plan_that_keeps_its_limits(vehicles):
    """The cheapest plans from wild states, sent to the servo of the simulator, slew limit and all, move the nozzle
    as the linear model says. Plans that heed the stops only do not."""
    vehicle, spec, delay = vehicles[20.0], MpcSpec(), nozzle_delay(vehicles[20.0])
    servo, ep, h = vehicle.plant.servo, nominal(1), DT / 10
    steps = tick_model(burn_model(vehicle, BURN_KNOTS), delay, DT, beyond=50)
    instants, limit = np.array([60, 200]), math.radians(5.0)
    reach = math.radians(20.0) * 2 * 0.9 * 0.03     # slew limit times the lag of the servo behind a ramp
    worst = {}
    for leads in (True, False):
        problem = planning_problem(steps, spec, instants, hold=2, delay=delay, leads=leads)
        span = np.repeat([limit, reach], [50, problem.a.shape[1] - 50])
        for i, tilt in ((0, 0.10), (1, -0.06)):
            z = np.zeros(12)
            z[0] = tilt
            plan = cheapest(problem, i, z, -span, span).reshape(-1, 2)
            angle, swing = torch.zeros(1, 2, dtype=F64), torch.zeros(1, 2, dtype=F64)
            sent = [np.zeros(2)] * 2 + [plan[k // 2] for k in range(50)]
            for k in range(50):
                z = steps.a[instants[i] + k] @ z + steps.b[instants[i] + k] @ plan[k // 2]
                arriving = torch.as_tensor(0.8 * sent[k + 1] + 0.2 * sent[k])[None]
                for _ in range(10):
                    faster = servo.rates(angle, swing, arriving, ep)
                    middle = servo.rates(angle + 0.5 * h * faster[0], swing + 0.5 * h * faster[1], arriving, ep)
                    angle, swing = angle + h * middle[0], swing + h * middle[1]
                worst[leads] = max(worst.get(leads, 0.0), np.degrees(np.abs(angle[0].numpy() - z[4:6]).max()))
    assert worst[True] < 0.02 and worst[False] > 1.0


def test_rows_are_planned_one_by_one(controllers):
    """Whatever the times are, and whether or not others have a limit in the way."""
    controller = controllers[40.0]
    nav, ref, memory = in_trouble(controller, 8)
    nav.quat[::2], nav.omega[::2], memory[::2] = quat_exp(0.01 * nav.omega[::2]), 0.01 * nav.omega[::2], 0.0
    for time in (nav.time, torch.full_like(nav.time, 1.234)):
        nav.time = time
        command, after = controller(nav, ref, memory)
        for i in range(8):
            alone = controller(rows(nav, [i]), rows(ref, [i]), memory[[i]])
            np.testing.assert_allclose(alone[0][0], command[i], atol=1e-12)
            np.testing.assert_allclose(alone[1][0], after[i], atol=1e-12)


def test_gradients_are_finite_with_and_without_limits(controllers):
    nav, ref, memory = in_trouble(controllers[40.0], 6)
    nav.omega[0], nav.quat[0], memory[0] = 0.0, ref.quat[0], 0.0
    leaves = [v.requires_grad_() for v in (nav.quat, nav.omega, memory)]
    command, after = controllers[40.0](nav, ref, memory)
    slopes = torch.autograd.grad(command.sum() + after.sum(), leaves)
    assert all(torch.isfinite(s).all() for s in slopes) and slopes[0][0].abs().sum() > 0


# --- in flight -------------------------------------------------------------------------------------------


def native(vehicle: Vehicle) -> SimpleNamespace:
    """What ``fly`` needs of a vehicle, with a plant that takes next to no time."""
    return SimpleNamespace(plant=CompiledPlant(vehicle.plant, background=False))


def recover(vehicle: Vehicle, controller: Controller, tilt_deg: list[float], start: float, seconds: float) -> np.ndarray:
    """Tilt (T + 1, B), deg, of rockets that lean over by ``tilt_deg`` about body x at the time ``start`` of the nominal climb."""
    batch, loop, plant = len(tilt_deg), loop_of(vehicle, controller), native(vehicle).plant
    begin = rows(vertical_flight(vehicle, [start]), [0] * batch)
    lean = torch.zeros(batch, 16, dtype=F64)
    lean[:, 3] = torch.deg2rad(torch.tensor(tilt_deg, dtype=F64))
    t, x, u, ctx = begin.time, displaced(begin.state, lean), begin.command, begin.ctx
    tilts = [tilt_angle(x[:, S.QUAT])]
    with torch.no_grad():
        memory = loop.initial_memory(t, plant.evaluate(t, x, u, ctx), x, ctx)
        for _ in range(round(seconds / DT)):
            u, _, _, memory = loop.tick(t, plant.evaluate(t, x, u, ctx), x, ctx, memory)
            x, t = plant.step(t, x, u, ctx, DT), t + DT
            tilts.append(tilt_angle(x[:, S.QUAT]))
    return torch.rad2deg(torch.stack(tilts))[..., 0].numpy()


def test_it_saves_a_rocket_with_a_slow_servo_that_the_regulator_loses(vehicles, controllers):
    regulator = LqrController.from_spec(LqrSpec(), vehicles[20.0], dt=DT)
    planned, regulated = (recover(vehicles[20.0], c, [4.0, 8.0], 1.2, 1.5) for c in (controllers[20.0], regulator))
    assert planned.max() < 9.0 and planned[-1].max() < 1.0
    assert regulated[-1, 1] > 20.0


def found_in(controller: MpcController) -> list[torch.Tensor]:
    """The misalignment (B, 2), rad, after every tick that ``controller`` is going to fly."""
    found, start = [], controller.observer.servo.memory_size
    controller.register_forward_hook(lambda module, given, result: found.append(result[1][:, start:start + 2]))
    return found


def lean(vehicle: Vehicle, controller: Controller, **ep) -> torch.Tensor:
    """Mean direction (B,) of the nose off the vertical, deg, from 2 to 2.5 s after ignition on the pad."""
    states = fly(native(vehicle), loop_of(vehicle, controller), nominal(3, **ep), 2.5)
    return torch.rad2deg(body_axis_w(states[-50:, :, S.QUAT]))[..., :2].mean(0).norm(dim=-1)


CROOKED = torch.tensor([[math.radians(0.5), math.radians(-1.0)], [0.0, 0.0], [0.0, 0.0]], dtype=F64)
UPSETS = dict(gimbal_bias=CROOKED, thrust_misalign=CROOKED.roll(1, 0), wind_scale=torch.tensor([[0.0], [0.0], [1.0]], dtype=F64))


def windy(**physics) -> Vehicle:
    """The Atlas on its pad, without free play in the linkage, on which any controller hunts."""
    air = EnvironmentSpec(wind=Wind(model="power_law", speed=3.0))
    return compile_vehicle(atlas_spec(backlash_deg=0.0), air, LaunchSpec(mode="pad"), physics=PhysicsOptions(**physics))


def test_a_crooked_linkage_is_measured():
    """It is exactly what the observer takes every disturbance for. Aerodynamics would add some that is real."""
    vehicle = windy(aerodynamics=False)
    controller = MpcController.from_spec(MpcSpec(), vehicle, dt=DT)
    found = found_in(controller)
    lean(vehicle, controller, **UPSETS)
    np.testing.assert_allclose(torch.rad2deg(found[-1][0]), [0.5, -1.0], atol=0.015)


def test_disturbances_leave_no_tilt():
    """A crooked linkage, a crooked motor, and wind, which never stops changing for a rocket that accelerates."""
    vehicle = windy()
    planned, regulated = (lean(vehicle, kind.from_spec(spec, vehicle, dt=DT), **UPSETS) for kind, spec in (
        (MpcController, MpcSpec()), (LqrController, LqrSpec(integral_max_deg_s=0.0))))
    assert regulated.min() > 0.8
    assert planned[:2].max() < 0.1 and planned[2] < 0.35 * regulated[2]


def test_nothing_is_learnt_before_the_rocket_is_free(vehicles):
    """On the pad and on the rail the nozzle turns nothing, which would look like a huge misalignment."""
    assert release_time(vehicles[100.0], DT) == 0.0
    pad, rail = atlas(launch=LaunchSpec(mode="pad")), atlas(launch=LaunchSpec(mode="rail", rail_length=1.5))
    climb = vertical_flight(pad, [release_time(pad, DT), release_time(rail, DT)])
    height, speed = climb.state[:, 2] - pad.plant.launch_state(pad.plant.context(nominal(1)))[0, 2], climb.state[:, 9]
    assert 0.0 < speed[0] < 0.2 and 1.5 < height[1] < 1.5 + speed[1] * DT
    controller = MpcController.from_spec(MpcSpec(), rail, dt=DT)
    found = found_in(controller)
    with torch.no_grad():
        memory, still = controller.initial_memory(1, dtype=F64), torch.zeros(1, 3, dtype=F64)
        for k in range(60):     # leaning on the rail, as if held there
            nav = NavState(torch.full((1, 1), k * DT, dtype=F64), quat_exp(torch.tensor([[0.03, 0.0, 0.0]], dtype=F64)), still, still, still[:, :1], still, still)
            memory = controller(nav, Reference(quat_exp(still), still), memory)[1]
    assert not torch.stack(found).any()


def test_a_long_delay_is_planned_for():
    """50 ms from command to servo instead of 10, known and unknown to the planner."""
    late = atlas(spec=atlas_spec(command_delay=0.05))
    knowing, unaware = (MpcController.from_spec(MpcSpec(), v, dt=DT) for v in (late, atlas()))
    a, b = (recover(late, c, [3.0], 1.5, 1.5)[:, 0] for c in (knowing, unaware))
    assert a[-50:].max() < 0.5 and b[-50:].max() > 2.0


def other_atlas(what: str) -> VehicleSpec:
    """The Atlas with another servo, or with one more thing to steer."""
    servos = {"first order": dict(model="first_order"), "no slew limit": dict(rate_limit_deg_s=None), "no delay": dict(command_delay=0.0)}
    spec = atlas_spec(**servos.get(what, {}))
    if what == "no delay":
        spec.avionics.compute_delay = 0.0
    if what == "wheel":
        spec.reaction_wheel = ReactionWheel()
    return spec


@pytest.mark.parametrize("what", ["first order", "no slew limit", "no delay", "wheel"])
def test_other_rockets_are_steered_too(what):
    """From the factory, at another control rate and in single precision."""
    vehicle = atlas(spec=other_atlas(what)).to(torch.float32)
    controller = build_controller(MpcSpec(), vehicle, dt=0.02)
    still = torch.zeros(2, 3)
    nav = NavState(torch.ones(2, 1), quat_exp(torch.tensor([[0.02, 0.0, 0.0], [0.3, 0.0, 0.0]])), still, still, still[:, :1], still, still)
    command, memory = controller(nav, Reference(quat_exp(still), still), controller.initial_memory(2, dtype=torch.float32))
    assert command.dtype == torch.float32 and command.shape == (2, vehicle.plant.controls.dim) and memory.shape == (2, controller.memory_size)
    assert -math.radians(3.0) < command[0, 1] < -0.02 and -math.radians(5.0) - 1e-6 < command[1, 1] < -0.05, "back, and as hard as the servo can"
    assert command[:, 0].abs().max() < 1e-4 and not command[:, 2:].any()


def test_atlas_is_stable_with_room_to_spare_during_the_whole_burn(vehicles, controllers):
    loop = linearize_loop(vehicles[100.0], loop_of(vehicles[100.0], controllers[100.0], "mahony"), np.linspace(*steered_window(vehicles[100.0]), 8))
    for i in range(8):
        found = loop.round_trip(i).scalars()
        assert found["stable"] and found["disc_margin"] > 0.45 and found["gain_margin_db"] > 6.0 and found["phase_margin_deg"] > 25.0, found
