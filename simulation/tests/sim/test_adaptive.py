"""The adaptive integrator against exact solutions, scipy and its own promises about batches and time."""

import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ellipj
from support.reference_models import CylinderMotor, UniformEnvironment, rod_airframe

from ember_sim.core.math3d import matvec, quat_exp, quat_mul, quat_rotate
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S, StateLayout
from ember_sim.dynamics.mass import MassModel
from ember_sim.dynamics.plant import LaunchGuide, Plant
from ember_sim.sim.adaptive import Event, IntegrationError, integrate, next_tick
from ember_sim.spec.simulation import PhysicsOptions, SimulationSpec

F64 = torch.float64
G = 9.81


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=F64)


def ball(t, x, ctx=None):
    """Height and vertical speed without air."""
    return torch.stack([x[:, 1], torch.full_like(x[:, 0], -G)], dim=-1)


def forced(t, x, ctx=None):
    """Damped oscillator with a sinusoidal force: smooth, not autonomous, no exact polynomial."""
    return torch.stack([x[:, 1], -x[:, 0] - 0.1 * x[:, 1] + torch.sin(1.7 * t[:, 0])], dim=-1)


def reference(f, t0, x0, t_end, **kw):
    """Independent high-order solution for one row."""
    rhs = lambda t, x: f(tensor([[t]]), tensor(x).reshape(1, -1))[0].numpy()  # noqa: E731
    return solve_ivp(rhs, (t0, t_end), x0, method="DOP853", rtol=1e-13, atol=1e-14, **kw)


HEIGHT = Event("ground", lambda t, x, c: x[:, 0], -1)
APOGEE = Event("apogee", lambda t, x, c: x[:, 1], -1)


# --- accuracy -----------------------------------------------------------------------------------


def test_fifth_order_steps_and_fourth_order_interpolation():
    ref = reference(forced, 0.0, [1.0, 0.3], 4.0, dense_output=True)
    errors = []
    for h in (0.2, 0.1, 0.05):
        s = integrate(forced, 0.0, tensor([[1.0, 0.3]]), t_end=4.0, rtol=1.0, atol=1.0, dt0=h, dt_max=h, sample_dt=0.0731)
        assert int(s.steps[0]) == round(4.0 / h), "a loose tolerance should leave the step at its maximum"
        errors.append((np.abs(s.x[0].numpy() - ref.y[:, -1]).max(), np.abs(s.samples.x[:, 0].numpy() - ref.sol(s.samples.t[:, 0].numpy()).T).max()))
    order = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    # The interpolant is locally of fifth order too, so both ratios are near 2^5.
    np.testing.assert_allclose(order, 5.0, atol=0.15)


def test_error_follows_the_tolerance():
    """Euler's equations of an asymmetric body: exact solution in Jacobi functions (Landau & Lifshitz, Mechanics, 37)."""
    i1, i2, i3 = 0.02, 0.05, 0.06

    def euler(t, x, c=None):
        a, b, c = x.unbind(-1)
        return torch.stack([(i2 - i3) / i1 * b * c, (i3 - i1) / i2 * c * a, (i1 - i2) / i3 * a * b], dim=-1)

    w0 = np.array([1.0, 0.0, 4.0])
    two_e, m2 = w0**2 @ [i1, i2, i3], w0**2 @ [i1**2, i2**2, i3**2]
    rate = math.sqrt((i3 - i2) * (m2 - two_e * i1) / (i1 * i2 * i3))
    modulus = (i2 - i1) * (two_e * i3 - m2) / ((i3 - i2) * (m2 - two_e * i1))
    sn, cn, dn, _ = ellipj(rate * 10.0, modulus)
    exact = np.array([w0[0] * cn, math.sqrt((two_e * i3 - m2) / (i2 * (i3 - i2))) * sn, w0[2] * dn])
    errors = []
    for tol in (1e-4, 1e-6, 1e-8, 1e-10):
        s = integrate(euler, 0.0, tensor([w0]), t_end=10.0, rtol=tol, atol=tol)
        errors.append(np.abs(s.x[0].numpy() - exact).max())
        assert errors[-1] < 100 * tol
    assert all(a > 20 * b for a, b in zip(errors, errors[1:])), errors


def test_torque_free_spin_of_the_plant_is_exact_including_attitude():
    """Axisymmetric body: precession about the angular momentum times spin about the axis."""
    motor = CylinderMotor(thrust=0.0)
    plant = Plant(UniformEnvironment(), motor, MassModel(rod_airframe(), motor))
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64))
    x0 = plant.layout.zeros(1, dtype=F64)
    q0, w0, u, t = quat_exp(tensor([[0.3, -0.2, 0.5]])), tensor([[1.0, -2.0, 15.0]]), torch.zeros(1, 2, dtype=F64), 1.5
    x0[:, S.QUAT], x0[:, S.OMEGA] = q0, w0
    inertia = plant.evaluate(torch.zeros(1, 1, dtype=F64), x0, u, ctx).mass.inertia
    it, ia = float(inertia[0, 0, 0]), float(inertia[0, 2, 2])
    h_w = quat_rotate(q0, matvec(inertia, w0))
    exact = quat_mul(quat_mul(quat_exp(h_w / it * t), q0), quat_exp(tensor([[0.0, 0.0, (1 - ia / it) * 15.0 * t]])))
    for rtol, allowed in ((1e-6, 1e-4), (1e-8, 1e-6)):     # after 23 rad of spin
        s = integrate(lambda t, x, c: plant(t, x, u, c), 0.0, x0, ctx, t_end=t, rtol=rtol, atol=rtol, layout=plant.layout)
        q = s.x[:, S.QUAT]
        assert float((1.0 - (q * exact).sum().abs()).clamp_min(0).mul(8).sqrt()) < allowed, "attitude error, rad"
        assert abs(float(q.norm()) - 1.0) < 1e-15
        assert float((quat_rotate(q, matvec(inertia, s.x[:, S.OMEGA])) - h_w).norm() / h_w.norm()) < allowed, "angular momentum"


def test_error_control_is_independent_of_the_axes():
    """A vector is judged by its length, so rotating the launch site must not change the steps taken."""
    layout = StateLayout()

    def drag(t, x, c):
        v = x[:, S.VEL]
        return torch.cat([v, torch.zeros_like(x[:, S.QUAT]), -0.02 * v * v.norm(dim=-1, keepdim=True), torch.zeros_like(x[:, 10:])], -1)

    x0 = layout.zeros(2, dtype=F64)
    x0[0, S.VEL] = tensor([100.0, 0.0, 0.0])
    x0[1, S.VEL] = tensor([60.0, 48.0, 64.0])
    s = integrate(drag, 0.0, x0, t_end=5.0, layout=layout)
    assert int(s.steps[0]) == int(s.steps[1])
    np.testing.assert_allclose(s.x[:, S.POS].norm(dim=-1), math.log(1 + 0.02 * 100 * 5) / 0.02, rtol=1e-6)


# --- events ---------------------------------------------------------------------------------------


def test_thrown_balls_reach_apogee_and_ground_at_the_exact_time():
    z0, v0 = np.array([0.0, 5.0, 100.0]), np.array([30.0, 12.0, -3.0])
    s = integrate(ball, 0.0, tensor(np.stack([z0, v0], -1)), t_end=math.inf, events=[APOGEE, Event("ground", HEIGHT.fn, -1, terminal=True)])
    impact = (v0 + np.sqrt(v0**2 + 2 * G * z0)) / G
    np.testing.assert_allclose(s.t[:, 0], impact, atol=2e-9)
    assert float(s.x[:, 0].abs().max()) < 1e-7
    t, x = s.events.first("apogee")
    np.testing.assert_allclose(t[:2], v0[:2] / G, atol=2e-9)
    np.testing.assert_allclose(x[:2, 0], (z0 + v0**2 / (2 * G))[:2], rtol=1e-12)
    assert math.isnan(t[2]) and torch.isnan(x[2]).all(), "the last ball only falls"


def test_event_accuracy_follows_the_tolerance_when_the_path_is_not_a_polynomial():
    """Quadratic drag. The reference is scipy's own event search at the tightest tolerance."""
    f = lambda t, x, c=None: ball(t, x) - torch.stack([torch.zeros_like(x[:, 0]), 0.02 * x[:, 1] * x[:, 1].abs()], -1)  # noqa: E731
    hits = [lambda t, x: x[1], lambda t, x: x[0]]
    hits[0].direction = hits[1].direction = -1
    ref = reference(f, 0.0, [0.0, 60.0], 20.0, events=hits)
    exact = np.array([ref.t_events[0][0], ref.t_events[1][-1]])
    for tol in (1e-5, 1e-7, 1e-9):
        s = integrate(f, 0.0, tensor([[0.0, 60.0]]), t_end=20.0, rtol=tol, atol=tol, events=[APOGEE, HEIGHT])
        assert np.abs(s.events.time[:2].numpy() - exact).max() < 10 * tol + 2e-9


def test_bouncing_ball():
    e, end = 0.8, 3.5

    def bounce(t, x, ctx, fired):
        return torch.where(fired["ground"], torch.stack([x[:, 0], -e * x[:, 1]], -1), x), ctx

    s = integrate(ball, 0.0, tensor([[1.0, 0.0]]), t_end=end, events=[HEIGHT], on_event=bounce)
    v, times = math.sqrt(2 * G), [math.sqrt(2 / G)]
    while times[-1] + 2 * e * v / G < end:
        v *= e
        times.append(times[-1] + 2 * v / G)
    np.testing.assert_allclose(s.events.time, times, atol=1e-8)
    since = end - times[-1]
    np.testing.assert_allclose(s.x[0], [e * v * since - G * since**2 / 2, e * v - G * since], atol=1e-6)


def test_simultaneous_events_are_reported_together():
    v = 20.0
    top = v / G
    f = lambda t, x, c: torch.cat([ball(t, x), torch.full_like(x[:, :1], 10.0 / top)], -1)  # noqa: E731
    calls = []
    events = [APOGEE, Event("line", lambda t, x, c: x[:, 2] - 10.0, 1), Event("next", lambda t, x, c: x[:, 2] - 10.001, 1)]
    integrate(f, 0.0, tensor([[0.0, v, 0.0]]), t_end=3.0, events=events,
              on_event=lambda t, x, c, fired: (calls.append({k for k, on in fired.items() if on}), (x, c))[1])
    assert calls == [{"apogee", "line"}, {"next"}]


@pytest.mark.parametrize("depth", [1.0, 1e-3, 1e-6, 1e-9, -1e-9, -1e-3])
def test_grazing_pass_is_caught_on_both_sides(depth):
    """Ball that rises ``depth`` above a line within one long step; the ends of the step look the same."""
    v = 20.0
    top, line = v / G, v**2 / (2 * G) - depth
    events = [Event("up", lambda t, x, c: x[:, 0] - line, 1), Event("down", lambda t, x, c: x[:, 0] - line, -1)]
    s = integrate(ball, 0.0, tensor([[0.0, v]]), t_end=2 * top, dt0=1.3 * top, events=events)
    if depth < 0:
        assert len(s.events.time) == 0
    else:
        half = math.sqrt(2 * depth / G)
        np.testing.assert_allclose(s.events.time, [top - half, top + half], atol=2e-9)


def pad_launch(events, **kw):
    """60 rockets resting at height 0 until their thrust passes their weight, somewhere inside a step."""
    when = torch.linspace(0.05, 0.15, 60, dtype=F64).unsqueeze(-1)
    burnout = when + 0.5

    def f(t, x, ctx):
        net = torch.where(t < burnout, 400.0 * (t - when), -G)
        return torch.cat([x[:, 1:], torch.where((x[:, :1] <= 0) & (x[:, 1:] <= 0), net.clamp_min(0.0), net)], -1)

    s = integrate(f, 0.0, torch.zeros(60, 2, dtype=F64), torch.zeros(60, 1, dtype=F64), t_end=60.0, dt_max=0.1, stops=lambda t, c: burnout, events=events, **kw)
    return s, when[:, 0].numpy()


def test_events_gated_by_the_flight_phase_survive_the_kink_at_liftoff():
    """At the kink the solution wobbles around zero by rounding. Watching height and speed only once airborne avoids it."""
    gated = lambda e: Event(e.name, lambda t, x, airborne: torch.where(airborne[:, 0] > 0.5, e.fn(t, x, None), 1.0), -1, e.terminal)  # noqa: E731
    s, when = pad_launch(
        [Event("liftoff", lambda t, x, c: x[:, 0] - 1e-6, 1), gated(APOGEE), gated(Event("ground", HEIGHT.fn, -1, terminal=True))],
        on_event=lambda t, x, airborne, fired: (x, torch.where(fired["liftoff"], 1.0, airborne)))
    assert len(s.events.time) == 3 * 60, "each event exactly once per rocket"
    # The height grows as 400 t^3 / 6 and passes a micrometre after (6e-6 / 400)^(1/3) s.
    np.testing.assert_allclose(s.events.first("liftoff")[0], when + (6e-6 / 400) ** (1 / 3), atol=1e-4)
    np.testing.assert_allclose(s.events.first("apogee")[0], when + 0.5 + 400 * 0.5**2 / 2 / G, rtol=1e-6)


def test_an_event_function_resting_at_zero_is_refused():
    with pytest.raises(IntegrationError, match="event function of apogee, ground rests at exactly zero"):
        pad_launch([APOGEE, HEIGHT])


def test_what_a_handler_changes_is_not_a_crossing():
    """The second event is switched on at apogee, when its height is already below the threshold of the first ball only."""
    low = Event("low", lambda t, x, falling: torch.where(falling[:, 0] > 0.5, x[:, 0] - 15.0, 1.0), -1)
    s = integrate(ball, 0.0, tensor([[0.0, 15.0], [0.0, 25.0]]), torch.zeros(2, 1, dtype=F64), t_end=6.0, events=[APOGEE, low],
                  on_event=lambda t, x, falling, fired: (x, torch.where(fired["apogee"], 1.0, falling)))
    t, _ = s.events.first("low")
    assert math.isnan(t[0])
    np.testing.assert_allclose(t[1], (25 + math.sqrt(25**2 - 2 * G * 15)) / G, atol=2e-9)


def test_leaving_exact_zero_is_not_a_crossing():
    s = integrate(ball, 0.0, tensor([[10.0, 0.0]]), t_end=1.0, events=[APOGEE])
    assert len(s.events.time) == 0


# --- stops ----------------------------------------------------------------------------------------


def test_a_jump_at_a_stop_is_not_averaged_into_any_step():
    pulse = lambda t, x, c: torch.cat([x[:, 1:], 40.0 * ((t >= 0.3) & (t < 0.7)).to(x.dtype)], -1)  # noqa: E731
    seen = []
    s = integrate(pulse, 0.0, tensor([[0.0, 0.0]]), t_end=2.0, stops=lambda t, c: tensor([[0.7, 0.3, 1e9]]),
                  on_stop=lambda t, x, c, hit: (seen.append((float(t), hit[0].tolist())), (x, c))[1])
    np.testing.assert_allclose(s.x[0], [40 * 0.4**2 / 2 + 40 * 0.4 * 1.3, 16.0], rtol=1e-14)
    assert int(s.rejections[0]) == 0
    assert seen == [(0.3, [False, True, False]), (0.7, [True, False, False])]
    blind = integrate(pulse, 0.0, tensor([[0.0, 0.0]]), t_end=2.0, dt_max=0.1)
    assert int(blind.rejections[0]) > 20 and abs(float(blind.x[0, 1]) - 16.0) > 1e-7, "without stops the jumps are found by trial and error"


def test_sampled_control_is_held_between_ticks():
    """Double integrator under a random command that changes at 100 Hz: the exact answer is a sum."""
    period, command = 0.01, tensor(np.random.default_rng(0).normal(size=100))
    ticks = []

    def on_tick(t, x, held, hit):
        ticks.append(float(t[0]))
        return x, torch.where(hit, command[torch.round(t / period).long().clamp_max(99)], held)

    s = integrate(lambda t, x, u: torch.cat([x[:, 1:], u], -1), 0.0, tensor([[0.0, 0.0]]), command[:1].reshape(1, 1), t_end=1.0,
                  stops=lambda t, u: next_tick(t, period), on_stop=on_tick, sample_dt=0.02, observe=lambda t, x, u: u)
    speed = np.concatenate([[0.0], np.cumsum(command.numpy() * period)])
    height = np.sum(speed[:-1] * period + command.numpy() * period**2 / 2)
    np.testing.assert_allclose(s.x[0], [height, speed[-1]], atol=1e-14)
    np.testing.assert_allclose(ticks, period * np.arange(1, 100), atol=1e-15)
    assert int(s.rejections[0]) == 0
    np.testing.assert_array_equal(s.samples.observed[:-1, 0, 0], command[::2])  # what holds from the sample on


def test_next_tick_never_repeats_or_skips():
    for dtype in (F64, torch.float32):
        t = torch.arange(20000, dtype=dtype).unsqueeze(-1) * 0.01
        torch.testing.assert_close(next_tick(t, 0.01), t + torch.tensor(0.01, dtype=dtype), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(next_tick(tensor([[0.0149], [0.0151]]), 0.01), [[0.02], [0.02]])


def test_a_jump_through_zero_at_a_stop_is_an_event():
    """Constant thrust that is suddenly there: liftoff happens at ignition, not in a step."""
    net = lambda t: 20.0 * (t >= 1.0).to(t.dtype) - G  # noqa: E731
    s = integrate(lambda t, x, c: torch.cat([x[:, 1:], net(t).clamp_min(0)], -1), 0.0, tensor([[0.0, 0.0]]), t_end=2.0,
                  stops=lambda t, c: torch.ones_like(t), events=[Event("liftoff", lambda t, x, c: net(t), 1)])
    assert s.events.time.tolist() == [1.0]
    np.testing.assert_allclose(s.x[0, 0], (20 - G) / 2, rtol=1e-13)


def march(t, z, v, cuts, t_end, accel, restitution):
    """Exact flight with constant acceleration between ``cuts`` and bounces at z = 0: final state and bounce times."""
    bounces = []
    for stop, a in zip([*cuts, t_end], accel):
        while True:
            left = stop - t
            falls = [r.real for r in np.roots([a / 2, v, z]) if abs(r.imag) < 1e-12 and 1e-9 < r.real <= left and v + a * r.real < 0]
            if not falls:
                t, z, v = stop, z + v * left + a * left**2 / 2, v + a * left
                break
            t, z, v = t + min(falls), 0.0, -restitution * (v + a * min(falls))
            bounces.append(t)
    return z, v, bounces


def test_random_pulses_and_bounces_match_an_exact_march():
    """60 balls with their own clocks, thrust programs and bounces, against an event-driven solution."""
    rng, b = np.random.default_rng(3), 60
    t0, z0, v0 = rng.uniform(0, 3, b), rng.uniform(0, 5, b), rng.uniform(2, 10, b)
    cuts = np.sort(t0[:, None] + rng.uniform(0, 3, (b, 4)), axis=1)
    cuts[:20] = np.maximum(np.round(cuts[:20], 1), t0[:20, None] + 0.01)      # some of them coincide
    accel = rng.uniform(-40, 10, (b, 5))
    when, push = tensor(cuts), tensor(accel)
    s = integrate(lambda t, x, c: torch.stack([x[:, 1], push.gather(1, (when <= t).sum(1, keepdim=True))[:, 0]], -1),
                  tensor(t0), tensor(np.stack([z0, v0], -1)), t_end=tensor(t0 + 3.0), stops=lambda t, c: when, events=[HEIGHT],
                  on_event=lambda t, x, c, fired: (torch.where(fired["ground"], x * tensor([1.0, -0.95]), x), c))
    assert int(s.rejections.sum()) == 0 and len(s.events.time) >= 100
    for i in range(b):
        z, v, bounces = march(t0[i], z0[i], v0[i], cuts[i], t0[i] + 3.0, accel[i], 0.95)
        np.testing.assert_allclose(s.events.time[s.events.row == i], bounces, atol=1e-7)
        np.testing.assert_allclose(s.x[i], [z, v], atol=1e-5)


# --- batches, samples, gradients --------------------------------------------------------------------


def gusty(t, x, start):
    """Ballistic flight in a time-dependent wind, with a 0.5 s thrust pulse at ``start``."""
    wind = torch.cat([3.0 * torch.sin(t), torch.zeros_like(t)], -1)
    v = x[:, 2:4] - wind
    thrust = 30.0 * ((t >= start) & (t < start + 0.5)).to(x.dtype)
    return torch.cat([x[:, 2:4], -0.03 * v.norm(dim=-1, keepdim=True) * v + torch.cat([0 * thrust, thrust - G], -1)], -1)


def test_rows_do_not_see_each_other():
    """Different clocks, stops, events and handlers per row; the batch must reproduce every row alone."""
    rng, b = np.random.default_rng(1), 5
    x0 = tensor(rng.normal(size=(b, 4)) * [5, 1, 10, 10] + [0, 30, 0, 20])
    t0 = tensor(rng.uniform(0, 1, (b, 1)))
    start = t0 + tensor(rng.uniform(0.1, 1, (b, 1)))

    def fly(rows):
        hop = lambda t, x, c, fired: (torch.where(fired["ground"], x * tensor([1, 1, 0.7, -0.6]), x), c)  # noqa: E731
        return integrate(gusty, t0[rows], x0[rows], start[rows], t_end=t0[rows] + 9.0, dt_max=0.5, sample_dt=0.1, on_event=hop,
                         events=[Event("apogee", lambda t, x, c: x[:, 3], -1), Event("ground", lambda t, x, c: x[:, 1], -1)],
                         stops=lambda t, c: torch.cat([c, c + 0.5], -1))

    together = fly(slice(None))
    assert len(set(together.steps.tolist())) > 1, "rows should need different step counts for this to prove anything"
    for i in range(b):
        alone, mine = fly(slice(i, i + 1)), together.events.row == i
        assert (int(alone.steps[0]), int(alone.rejections[0])) == (int(together.steps[i]), int(together.rejections[i]))
        assert mine.sum() >= 2
        for a, c in ((alone.x[0], together.x[i]), (alone.samples.x[:, 0], together.samples.x[:, i]), (alone.events.time, together.events.time[mine])):
            torch.testing.assert_close(a, c, rtol=1e-12, atol=1e-12)


def test_ended_rows_stay_frozen_while_others_continue():
    x0 = tensor([[1.0, 0.0], [50.0, 0.0]])
    s = integrate(ball, 0.0, x0, t_end=10.0, sample_dt=0.25, events=[Event("ground", HEIGHT.fn, -1, terminal=True)])
    alive = s.samples.alive
    assert alive[:, 0].sum() == 2 and alive[:, 1].sum() == 13    # impact after 0.45 s and 3.19 s
    np.testing.assert_allclose(s.samples.t[:, 0], 0.25 * np.arange(13))
    np.testing.assert_allclose(s.samples.x[2:, 0], np.broadcast_to(s.x[0].numpy(), (11, 2)))
    np.testing.assert_allclose(s.x[:, 1], -np.sqrt(2 * G * x0[:, 0].numpy()), rtol=1e-8)


def test_samples_do_not_shorten_steps():
    kw = dict(t_end=4.0, rtol=1e-8, atol=1e-8)
    plain = integrate(forced, 0.0, tensor([[1.0, 0.3]]), **kw)
    sampled = integrate(forced, 0.0, tensor([[1.0, 0.3]]), sample_dt=0.01, **kw)
    assert plain.evaluations == sampled.evaluations and len(sampled.samples.t) == 401
    ref = reference(forced, 0.0, [1.0, 0.3], 4.0, dense_output=True)
    np.testing.assert_allclose(sampled.samples.x[:, 0], ref.sol(sampled.samples.t[:, 0].numpy()).T, atol=5e-8)
    torch.testing.assert_close(sampled.samples.x[-1], sampled.x, rtol=0, atol=0)


def test_gradients_include_the_motion_of_the_event():
    """Bounce at a time that depends on every parameter; exact derivatives of the closed form."""
    t_end = 1.5

    def simulated(p):
        z0, g, e = p.unbind(-1)
        f = lambda t, x, c: torch.stack([x[:, 1], -g * torch.ones_like(x[:, 0])], -1)  # noqa: E731
        hop = lambda t, x, c, fired: (torch.where(fired["ground"], torch.stack([x[:, 0], -e * x[:, 1]], -1), x), c)  # noqa: E731
        s = integrate(f, 0.0, torch.stack([z0, torch.zeros_like(z0)], -1), t_end=t_end, dt_max=0.2, events=[HEIGHT], on_event=hop, sample_dt=1.3)
        return torch.cat([s.x[0], s.events.time, s.samples.x[1, 0]])

    def exact(p):
        z0, g, e = p.unbind(-1)
        hit = torch.sqrt(2 * z0 / g)
        after = lambda t: torch.cat([e * g * hit * (t - hit) - g * (t - hit) ** 2 / 2, e * g * hit - g * (t - hit)])  # noqa: E731
        return torch.cat([after(t_end), hit, after(1.3)])

    p = tensor([[2.0, G, 0.9]])
    torch.testing.assert_close(simulated(p), exact(p), rtol=1e-7, atol=1e-7)
    jacobian = torch.autograd.functional.jacobian
    torch.testing.assert_close(jacobian(simulated, p), jacobian(exact, p), rtol=1e-6, atol=1e-6)


def test_a_switch_works_as_an_event_function_with_gradients_enabled():
    """A function without a derivative still fires on time; its time is then a constant."""
    x0 = tensor([[0.0, 20.0]]).requires_grad_(True)
    s = integrate(ball, 0.0, x0, t_end=1.0, events=[Event("ten metres", lambda t, x, c: torch.where(x[:, 0] > 10.0, 1.0, -1.0), 1)])
    np.testing.assert_allclose(s.events.time.detach(), (20 - math.sqrt(400 - 20 * G)) / G, atol=2e-9)
    s.x.sum().backward()
    np.testing.assert_allclose(x0.grad, [[1.0, 2.0]], rtol=1e-9)


def test_single_precision():
    s = integrate(ball, 0.0, tensor([[10.0, 20.0]]).float(), t_end=20.0, rtol=1e-4, atol=1e-4, dt_max=0.1, sample_dt=0.5,
                  events=[APOGEE, Event("ground", HEIGHT.fn, -1, terminal=True)])
    assert s.x.dtype == s.samples.x.dtype == torch.float32
    np.testing.assert_allclose([float(s.events.first("apogee")[0]), float(s.t)], [20 / G, (20 + math.sqrt(400 + 20 * G)) / G], rtol=1e-5)


def test_single_precision_flies_at_the_default_tolerance():
    """``SimulationSpec(dtype="float32")`` has to work without touching the tolerances as well."""
    spec = SimulationSpec(dtype="float32")
    s = integrate(forced, 0.0, tensor([[1.0, 0.3]]).float(), t_end=40.0, rtol=spec.rtol, atol=spec.atol, dt0=spec.dt, dt_max=spec.dt_max)
    np.testing.assert_allclose(s.x[0], reference(forced, 0.0, [1.0, 0.3], 40.0).y[:, -1], atol=2e-5)


# --- loud failures ----------------------------------------------------------------------------------


def test_failures_say_what_to_fix():
    layout = StateLayout(flex=4)

    def broken(t, x, c):
        return torch.where((t > 0.1) & (torch.arange(21) == S.OMEGA.start + 1), math.nan, torch.zeros_like(x))

    with pytest.raises(IntegrationError, match=r"row 1 at t = 0\.1.*omega\[1\] is not finite") as caught:
        integrate(broken, tensor([[0.0], [0.05]]), layout.zeros(2, dtype=F64), t_end=tensor([[0.08], [1.0]]), layout=layout)
    assert caught.value.row == 1, "a batch run can drop the row and carry on"
    with pytest.raises(IntegrationError, match=r"underflow.*x\[0\].*add a stop or an event"):
        integrate(lambda t, x, c: x**2, 0.0, tensor([[1.0]]), t_end=2.0)
    # A handler that puts the ball back just above the ground only buys half a microsecond each time.
    lift = lambda t, x, c, fired: (torch.where(fired["ground"], tensor([[1e-12, 0.0]]), x), c)  # noqa: E731
    with pytest.raises(IntegrationError, match=r"\(ground\) keep firing"):
        integrate(ball, 0.0, tensor([[1.0, 0.0]]), t_end=8.0, events=[HEIGHT], on_event=lift)
    kw = dict(t_end=4.0, rtol=1.0, atol=1.0, dt0=1.0, dt_max=1.0)
    with pytest.raises(IntegrationError, match="no end after 3 steps"):
        integrate(forced, 0.0, tensor([[1.0, 0.3]]), max_steps=3, **kw)
    assert int(integrate(forced, 0.0, tensor([[1.0, 0.3]]), max_steps=4, **kw).steps) == 4


@pytest.mark.parametrize("change, message", [
    (dict(rtol=1e-16), "rtol"), (dict(t_end=-1.0), "t_end"), (dict(dt0=0.0), "dt0"), (dict(events=[HEIGHT, HEIGHT]), "unique"),
    (dict(layout=StateLayout()), r"\(batch, 17\)"),
])
def test_bad_arguments(change, message):
    with pytest.raises(ValueError, match=message):
        integrate(ball, 0.0, tensor([[1.0, 0.0]]), **{"t_end": 1.0, **change})


# --- with the plant -----------------------------------------------------------------------------------


def test_vacuum_flight_matches_the_rocket_equation():
    """Rail, burnout stop, apogee and landing of a complete flight, all known in closed form."""
    ve, thrust, m_dry, m_prop, rail = 1000.0, 30.0, 1.1, 0.06, 1.0
    motor = CylinderMotor(thrust=thrust, ve=ve, prop_mass=m_prop)
    airframe = rod_airframe()
    burn = float(motor.burn_time[0])
    plant = Plant(UniformEnvironment(g=G), motor, MassModel(airframe, motor), guide=LaunchGuide((0, 0, 1.0), rail), options=PhysicsOptions(mass_flow_forces=False))
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    x0, u = plant.launch_state(ctx), torch.zeros(1, 2, dtype=F64)
    start = float(x0[0, 2])

    def release(t, x, ctx, fired):
        return x, ctx.replace(on_rail=torch.where(fired["rail_exit"], 0.0, ctx.on_rail))

    s = integrate(lambda t, x, c: plant(t, x, u, c), 0.0, x0, ctx, t_end=60.0, layout=plant.layout, dt_max=0.5,
                  stops=lambda t, c: c.t_ignite + burn, on_event=release, events=[
                      Event("rail_exit", lambda t, x, c: x[:, 2] - start - rail, 1), Event("apogee", lambda t, x, c: x[:, 9], -1),
                      Event("landing", lambda t, x, c: x[:, 2] - start, -1, terminal=True)])
    m0, flow = m_dry + m_prop, thrust / ve
    mass = lambda t: m0 - flow * t  # noqa: E731
    speed = lambda t: ve * math.log(m0 / mass(t)) - G * t  # noqa: E731
    height = lambda t: ve * (t + mass(t) / flow * math.log(mass(t) / m0)) - G * t**2 / 2  # noqa: E731
    apogee = burn + speed(burn) / G
    peak = height(burn) + speed(burn) ** 2 / (2 * G)
    expected = [brentq(lambda t: height(t) - rail, 1e-3, burn), apogee, apogee + math.sqrt(2 * peak / G)]
    np.testing.assert_allclose(s.events.time, expected, rtol=1e-7)
    np.testing.assert_allclose(s.events.first("apogee")[1][0, 2] - start, peak, rtol=1e-7)
    assert float(s.ctx.on_rail) == 0.0
    assert s.evaluations < 700
