"""The regulator against other ways of solving the same problem, and on the Atlas."""

import math

import numpy as np
import pytest
import scipy.linalg
import torch
from control.flying import DT, F64, atlas, atlas_spec, loop_of

from ember_sim.control.analysis import linearize_loop
from ember_sim.control.base import NavState, Reference
from ember_sim.control.linearize import ATTITUDE, INTEGRAL, RATE, SERVO, burn_model, steered_window
from ember_sim.control.lqr import LqrController, design, riccati
from ember_sim.core.math3d import quat_exp
from ember_sim.spec.control import LqrSpec


@pytest.fixture(scope="module")
def vehicle():
    return atlas()


@pytest.fixture(scope="module")
def model(vehicle):
    return burn_model(vehicle, 40)


def test_frozen_in_time_it_is_the_continuous_regulator(model):
    """Constant coefficients and a short tick: the recursion has to forget where it started and settle on
    the solution of the continuous algebraic Riccati equation."""
    m = model.keep(ATTITUDE + RATE + SERVO).at([2.0])
    q, r = np.diag([800.0, 800.0, 3.0, 3.0, 0, 0, 0, 0]), 300.0 * np.eye(2)
    exact = np.linalg.solve(r, m.b[0].T @ scipy.linalg.solve_continuous_are(m.a[0], m.b[0], q, r))
    errors = []
    for dt in (2e-3, 1e-3):
        step, last = m.discrete(dt), model.keep(ATTITUDE + RATE + SERVO).at([0.4]).discrete(dt)
        n = round(4.0 / dt)     # four seconds, ending in another condition of the burn
        a, b = np.concatenate([np.repeat(step.a, n, axis=0), last.a]), np.concatenate([np.repeat(step.b, n, axis=0), last.b])
        gains = riccati(a, b, dt * q, dt * r)
        assert np.abs(gains[-1] - gains[0]).max() > 0.05 * np.abs(gains[0]).max(), "the two conditions should differ"
        errors.append(np.abs(gains[0] - exact).max() / np.abs(exact).max())
    assert errors[1] < 0.02 and errors[0] / errors[1] == pytest.approx(2.0, rel=0.1), "the error should fall with the tick"


def test_recursion_minimises_the_cost_of_a_changing_system(model):
    """The first commands of the regulator against the solution of one large least-squares problem over
    all commands at once, through ignition, where the coefficients change fastest."""
    steps = 60
    m = model.with_instant_servo().keep(ATTITUDE + RATE).at(0.17 + DT * np.arange(steps)).discrete(DT)
    q, r = np.diag([800.0, 800.0, 3.0, 3.0]), 300.0 * np.eye(2)
    gains = riccati(m.a, m.b, q, r)
    end = scipy.linalg.cholesky(scipy.linalg.solve_discrete_are(m.a[-1], m.b[-1], q, r))
    start = np.array([0.05, -0.02, 0.1, 0.3])

    # x[k] = from_start[k] @ start + from_commands[k] @ commands
    from_start, from_commands, rows, right = np.eye(4), np.zeros((4, 2 * steps)), [], []
    for k in range(steps):
        rows.append(np.sqrt(q) @ from_commands)
        right.append(np.sqrt(q) @ from_start @ start)
        from_start, from_commands = m.a[k] @ from_start, m.a[k] @ from_commands
        from_commands[:, 2 * k: 2 * k + 2] += m.b[k]
    rows += [end @ from_commands, math.sqrt(300.0) * np.eye(2 * steps)]
    right += [end @ from_start @ start, np.zeros(2 * steps)]
    best = np.linalg.lstsq(np.vstack(rows), -np.concatenate(right), rcond=None)[0].reshape(-1, 2)

    x, flown = start, []
    for k in range(steps):
        flown.append(-gains[k] @ x)
        x = m.a[k] @ x + m.b[k] @ flown[-1]
    np.testing.assert_allclose(flown, best, atol=1e-9)


@pytest.mark.parametrize("spec", [LqrSpec(), LqrSpec(integral_max_deg_s=0.0), LqrSpec(tilt_max_deg=5.0, knots=12)])
def test_atlas_is_stable_with_room_to_spare_during_the_whole_burn(vehicle, spec):
    controller = LqrController.from_spec(spec, vehicle, dt=DT)
    loop = linearize_loop(vehicle, loop_of(vehicle, controller), np.linspace(*steered_window(vehicle), 12))
    assert np.abs(np.linalg.eigvals(loop.round_trip(11).a)).max() > 1.05, "on its own the rocket falls over"
    for i in range(12):
        found = loop.round_trip(i).scalars()
        assert found["stable"] and found["gain_margin_db"] > 6.0 and found["gain_reduction_db"] > 4.0 and found["phase_margin_deg"] > 25.0, found


def test_gains_rise_as_the_rocket_gets_faster(vehicle):
    gains = LqrController.from_spec(LqrSpec(), vehicle, dt=DT).gain_schedule()
    assert {"time", "kp", "ki", "kd", "k_gimbal", "k_gimbal_rate", "k_pending1", "k_pending2"} == set(gains)
    assert len(gains["time"]) == 40 and all(len(g) == 40 for g in gains.values())
    later = gains["time"] > 0.6
    assert gains["kp"][later].min() > 1.0 and gains["kp"][-1] > 1.4 * np.interp(0.8, gains["time"], gains["kp"])
    assert (gains["kd"] > 0).all() and (gains["ki"] > 0).all()


def test_a_wind_that_takes_all_of_the_nozzle_leaves_a_regulator():
    """Where the stops are makes no difference to the gains, even if the nozzle stands at one of them to hold the nose up."""
    far, near = (LqrController.from_spec(LqrSpec(), atlas(12.0, spec=atlas_spec(limit_deg=limit)), dt=DT).gain_schedule()["kp"] for limit in (5.0, 1.5))
    np.testing.assert_allclose(near, far, rtol=0.05)


def test_both_axes_push_against_the_tilt(vehicle):
    controller = LqrController.from_spec(LqrSpec(), vehicle, dt=DT)
    quat = quat_exp(torch.tensor([[0.02, 0.0, 0.0], [0.0, 0.02, 0.0]], dtype=F64))
    zero = quat.new_zeros(2, 3)
    nav = NavState(quat.new_full((2, 1), 2.0), quat, zero, zero, zero[:, :1], zero, zero)
    ref = Reference(quat_exp(zero), zero)
    command, memory = controller(nav, ref, controller.initial_memory(2, dtype=F64))
    kp = np.interp(2.0, controller.gain_schedule()["time"], controller.gain_schedule()["kp"])
    np.testing.assert_allclose(command.numpy(), [[0.0, -0.02 * kp], [0.02 * kp, 0.0]], atol=1e-4)
    np.testing.assert_allclose(memory[:, :2], [[0.02 * DT, 0.0], [0.0, 0.02 * DT]], atol=1e-7)


def test_integral_stops_at_its_limit(vehicle):
    controller = LqrController.from_spec(LqrSpec(integral_max_deg_s=1.0), vehicle, dt=DT)
    memory = controller.initial_memory(1, dtype=F64)
    memory[:, 0] = math.radians(1.0) - 1e-6
    quat = quat_exp(torch.tensor([[0.1, 0.0, 0.0]], dtype=F64))
    zero = quat.new_zeros(1, 3)
    _, memory = controller(NavState(zero[:, :1], quat, zero, zero, zero[:, :1], zero, zero), Reference(quat_exp(zero), zero), memory)
    assert memory[0, 0].item() == pytest.approx(math.radians(1.0))


def test_a_first_order_servo_has_no_rate_to_feed_back():
    v = atlas(spec=atlas_spec(model="first_order"))
    controller = LqrController.from_spec(LqrSpec(), v, dt=DT)
    gains = controller.gain_schedule()
    assert np.all(gains["k_gimbal_rate"] == 0.0) and np.all(gains["k_gimbal"][5:] > 0.1)


def test_without_the_actuator_only_tilt_rate_and_integral_are_fed_back(model):
    states = ATTITUDE + RATE + INTEGRAL
    gains = design(model, LqrSpec(include_actuator=False), states, dt=DT, delay=0.0)
    m = model.with_instant_servo().keep(ATTITUDE + RATE).at([2.0])
    # Static servo, no integral: the textbook double integrator with a tipping moment, per axis
    # rate' = mu tilt - d rate + g angle, whose optimal tilt gain is (mu + sqrt(mu^2 + g^2 q / r)) / g.
    mu, g = m.a[0, 2, 0], m.b[0, 2, 1]
    plain = design(model, LqrSpec(include_actuator=False, integral_max_deg_s=0.0), states, dt=1e-3, delay=0.0)
    at = lambda table, i: np.interp(2.0, model.time, table[:, 1, i])  # noqa: E731
    assert at(plain, 0) == pytest.approx((mu + math.sqrt(mu**2 + g**2 * (3.0 / 2.0) ** 2)) / g, rel=0.03)
    assert np.all(plain[:, :, 4:] == 0.0) and at(gains, 4) > 0.1
