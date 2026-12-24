"""Margins against closed forms, against the definition, and against simulated loops that go unstable."""

import json
import math

import numpy as np
import pytest
import torch
from control.firmware_pid import COMPILER, FIRMWARE, FirmwarePid, compile_firmware
from control.flying import DT, F64, atlas, atlas_spec, fly_frozen, loop_of, nominal
from scipy.optimize import brentq

from ember_sim.control.analysis import disc_margin, linearize_loop, loop_analysis, margins
from ember_sim.control.base import Controller, Reference, ZeroController
from ember_sim.control.guidance_base import Guidance, HoldVertical
from ember_sim.control.indi import IndiController
from ember_sim.control.linearize import ATTITUDE, DRIFT, RATE, SERVO, displaced, rows, state_names, steered_window, vertical_flight
from ember_sim.control.lqr import LqrController
from ember_sim.control.pid import PidController, nozzle_for
from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import quat_conj, quat_error, quat_exp, quat_mul
from ember_sim.core.state import S
from ember_sim.estimation.base import TruthEstimator
from ember_sim.runs import json_safe
from ember_sim.sensors.base import Measurement, SensorSuite
from ember_sim.sim.loop import ClosedLoop
from ember_sim.spec.control import EstimatorSpec, IndiSpec, LqrSpec, PidSpec

DESIGNS = {
    "pid": lambda v: PidController.from_spec(PidSpec(), v, dt=DT),
    "lqr": lambda v: LqrController.from_spec(LqrSpec(), v, dt=DT),
    "indi": lambda v: IndiController.from_spec(IndiSpec(), v, dt=DT),
}


@pytest.fixture(scope="module")
def smooth():
    """The Atlas without free play, the one thing in its loop that has no slope."""
    return atlas(spec=atlas_spec(backlash_deg=0.0))


# --- margins of a given transfer function ---------------------------------------------------


def test_margins_of_an_unstable_second_order_rocket_worked_by_hand():
    """tilt'' = mu tilt + g angle with angle = -(kp tilt + kd tilt'), alone and with a delay."""
    mu, g, kp, kd = 25.0, 90.0, 0.8, 0.15
    w = np.concatenate([[0.0], np.geomspace(1e-3, 1e4, 6000)])
    loop = g * (kp + 1j * kd * w) / (w**2 + mu) * -1.0
    # |L| = 1 is a quadratic in w^2, and the phase of -L is that of the controller.
    p = 2 * mu - (kd * g) ** 2
    crossover = math.sqrt(-p / 2 + math.sqrt(p**2 / 4 - mu**2 + (kp * g) ** 2))
    lead = math.atan(kd * crossover / kp)
    most, least, phase, found, delay = margins(w, loop)
    assert most == math.inf                                     # nothing but phase lead
    assert least == pytest.approx(mu / (kp * g))                # static: the push has to beat the tipping moment
    assert found == pytest.approx(crossover, rel=1e-4)
    assert phase == pytest.approx(lead, rel=1e-4) and delay == pytest.approx(lead / crossover, rel=1e-4)

    late = 0.03
    w_flip = brentq(lambda x: math.atan(kd * x / kp) - late * x, 5.0, 60.0)
    most, least, phase, _, delay = margins(w, loop * np.exp(-1j * late * w))
    assert most == pytest.approx((w_flip**2 + mu) / (g * math.hypot(kp, kd * w_flip)), rel=1e-4)
    assert least == pytest.approx(mu / (kp * g))
    assert phase == pytest.approx(lead - late * crossover, rel=1e-3) and delay == pytest.approx(lead / crossover - late, rel=1e-3)


@pytest.mark.parametrize("garbage", [np.inf + 0j, np.nan + 0j, -1e13 + 1e12j, 1e11 - 1e13j])
def test_an_integrator_leaves_the_static_value_open(garbage):
    """At zero frequency an integrator divides by zero, or by a rounding error of any sign and phase."""
    w = np.concatenate([[0.0], np.geomspace(1e-4, 1e3, 3000)])
    s = 1j * w[1:]
    kp, ki, g, mu = 0.8, 0.4, 90.0, 25.0        # the rocket above, with an integral, steered without delay
    loop = np.append(garbage, (kp + ki / s + 0.15 * s) * g / (s**2 - mu))
    most, least, *_ = margins(w, loop)
    # Closed loop: s^3 + 0.15 g s^2 + (kp g - mu) s + ki g with every gain times k. By Routh it is stable as long as
    # 0.15 g k (kp g k - mu) > ki g k.
    assert most == math.inf and least == pytest.approx((ki / 0.15 + mu) / (kp * g), rel=1e-4)


def test_disc_margin_is_the_smallest_disc_that_reaches_instability():
    """For L = 25 / (s^3 + 10 s^2 + 10 s + 10), by the definition: roots of the loop with the factor
    (1 + d / 2) / (1 - d / 2) in it, for d all around circles just inside and just outside the margin."""
    w = np.concatenate([[0.0], np.geomspace(1e-3, 1e3, 4000)])
    loop = 25.0 / np.polyval([1, 10, 10, 10], 1j * w)
    most, *_ = margins(w, loop)
    assert most == pytest.approx(90.0 / 25.0, rel=1e-4)         # the denominator is -90 at w^2 = 10
    alpha = disc_margin(loop[:, None, None] * np.eye(2))

    def slowest(size: float) -> float:
        d = size * np.exp(1j * np.linspace(0, 2 * np.pi, 721))
        return max(np.roots(np.array([1, 10, 10, 10]) * (1 - x / 2) + np.array([0, 0, 0, 25]) * (1 + x / 2)).real.max() for x in d)

    assert slowest(0.99 * alpha) < 0 < slowest(1.01 * alpha)


def test_disc_margin_counts_interaction_between_the_channels():
    """A loop that also shakes its neighbour hard can take less, although the poles are the same."""
    w = np.geomspace(1e-2, 1e2, 500)
    single = 4.0 / (1j * w * (0.2j * w + 1.0))
    apart = single[:, None, None] * np.eye(2)
    mixed = single[:, None, None] * np.array([[1.0, 6.0], [0.0, 1.0]])
    assert disc_margin(mixed) < 0.5 * disc_margin(apart)


# --- the linear loop against the simulated one ---------------------------------------------------


def transition_poles(vehicle, loop, time: float, *, drift: bool = False, **ep) -> np.ndarray:
    """Eigenvalues of one simulated tick, by central differences through the real loop and the real plant."""
    plant, h = vehicle.plant, 1e-6
    x0, free = rows(vertical_flight(vehicle, [time]), [0]), torch.ones(1, plant.layout.dim, dtype=F64)
    x0.ctx = x0.ctx.replace(ep=nominal(1, **ep))
    free[:, S.POS] = free[:, S.VEL] = float(drift)
    with torch.no_grad():
        still = x0.time, plant.evaluate(x0.time, x0.state, x0.command, x0.ctx), x0.state, x0.ctx
        memory = loop.initial_memory(*still)
        for _ in range(60):     # recurrent networks take a while to settle
            memory = loop.tick(*still, memory)[-1]
    motion = [state_names(plant).index(name) for name in ATTITUDE + RATE + SERVO + (DRIFT[2:] if drift else ())]
    sizes = [len(motion), memory.controller.shape[1], memory.chain.shape[1], 2]
    n = sum(sizes)
    step = h * torch.cat([torch.eye(n, dtype=F64), -torch.eye(n, dtype=F64)])
    moved, controller, chain, held = step.split(sizes, dim=-1)
    start, memory = rows((x0, memory), [0] * 2 * n)
    offset = torch.zeros(2 * n, plant.layout.dim - 1, dtype=F64)
    offset[:, motion] = moved
    x, t, ctx = displaced(start.state, offset), start.time, start.ctx
    memory.controller, memory.chain = memory.controller + controller, memory.chain + chain
    with torch.no_grad():
        u, _, _, after = loop.tick(t, plant.evaluate(t, x, start.command + held, ctx), x, ctx, memory)
        for _ in range(4):
            x = rk4_step(lambda _, state: free * plant(t, state, u, ctx), t, x, DT / 4)
    turn = 2.0 * quat_mul(quat_conj(start.state[:, S.QUAT]), x[:, S.QUAT])[:, :2]
    parts = [turn, x[:, S.OMEGA][:, :2], x[:, S.GIMBAL], x[:, S.GIMBAL_RATE], x[:, S.VEL][:, :2 if drift else 0], after.controller, after.chain, u]
    up, down = torch.cat(parts, dim=-1).chunk(2)
    return np.linalg.eigvals(((up - down) / (2 * h)).T.numpy())


def distance(closed: np.ndarray, simulated: np.ndarray, faintest: float = 0.02) -> float:
    """From the poles of the analysis to the nearest ones of the simulation. Faster ones than ``faintest`` are
    left out: they are multiple poles at zero, which rounding scatters."""
    return max(np.abs(simulated - z).min() for z in closed if abs(z) > faintest)


def limits(vehicle, loop, time: float) -> dict[str, tuple[float, float]]:
    """Gain or extra delay at which the analysis says stability ends, and the direction in which it does."""
    found = linearize_loop(vehicle, loop, [time]).round_trip(0).scalars()
    return {
        "more gain": (10 ** (found["gain_margin_db"] / 20), 1), "less gain": (10 ** (-found["gain_reduction_db"] / 20), -1),
        "more delay": (found["delay_margin"], 1),
    }


@pytest.mark.parametrize("name", DESIGNS)
def test_poles_are_those_of_one_simulated_tick(smooth, name):
    loop = loop_of(smooth, DESIGNS[name](smooth))
    _, closed = linearize_loop(smooth, loop, [2.0]).round_trip(0).poles()
    assert len(closed) >= 14 and distance(closed, transition_poles(smooth, loop, 2.0)) < 5e-5


class OffCentre(SensorSuite):
    """An ideal IMU 0.3 m ahead of the centre of mass, where it feels every angular acceleration."""

    def forward(self, t, out, x, ep, memory, generator=None):
        accel = out.specific_force_b + torch.linalg.cross(out.omega_dot, x.new_tensor([[0.0, 0.0, 0.3]]).expand(len(x), 3))
        return Measurement(x[:, S.OMEGA], accel, out.air.pressure, torch.ones_like(t)), memory


class SoftOnTheAccelerometer(Controller):
    """Rate damping that also gives way to the sideways force it feels."""

    dt = DT

    def forward(self, nav, ref, memory):
        return nozzle_for(-0.1 * nav.omega[:, :2] + 0.02 * nav.accel[:, :2], 2), memory


def test_the_jerk_of_the_servo_reaches_the_accelerometer(smooth):
    """The motor swings as the command of the last tick told it, and the airframe recoils at once."""
    chain = loop_of(smooth, SoftOnTheAccelerometer()).chain
    loop = ClosedLoop(sensors=OffCentre(), estimator=TruthEstimator(), guidance=HoldVertical(), chain=chain, controller=SoftOnTheAccelerometer())
    _, closed = linearize_loop(smooth, loop, [2.0]).round_trip(0).poles()
    assert distance(closed, transition_poles(smooth, loop, 2.0)) < 5e-5


def test_drifting_sideways_adds_slow_modes_and_costs_a_little(smooth):
    loop = loop_of(smooth, DESIGNS["pid"](smooth))
    held, drifting = (linearize_loop(smooth, loop, [2.0], drift=drift).round_trip(0) for drift in (False, True))
    _, closed = drifting.poles()
    assert len(closed) == len(held.a) + 2 and distance(closed, transition_poles(smooth, loop, 2.0, drift=True)) < 5e-4
    a, b = held.scalars(), drifting.scalars()
    assert a["phase_margin_deg"] - 4.0 < b["phase_margin_deg"] < a["phase_margin_deg"]
    assert a["gain_reduction_db"] - 3.0 < b["gain_reduction_db"] < a["gain_reduction_db"]


@pytest.mark.parametrize("name", DESIGNS)
def test_a_simulated_tick_loses_stability_at_the_margins(smooth, name):
    """The gimbal gain and the transport delay of the simulated rocket, half a percent before and after the limit."""
    loop = loop_of(smooth, DESIGNS[name](smooth))
    for what, (limit, direction) in limits(smooth, loop, 2.0).items():
        largest = [
            np.abs(transition_poles(smooth, loop, 2.0, **({"control_delay": x} if what == "more delay" else {"gimbal_gain": x}))).max()
            for x in (limit * (1 - 0.005 * direction), limit * (1 + 0.005 * direction))
        ]
        assert largest[0] < 1.0 < largest[1], (what, limit, largest)


@pytest.mark.parametrize("name", DESIGNS)
def test_every_gain_between_the_margins_is_stable_and_none_just_outside(smooth, name):
    """Over the whole burn, by the poles of the closed loop. The frequency response must neither miss a
    crossover nor see one that is not there."""
    model = linearize_loop(smooth, loop_of(smooth, DESIGNS[name](smooth)), np.linspace(*steered_window(smooth), 16))
    size = lambda r, k: np.abs(np.linalg.eigvals(r.a + k * r.b @ r.c)).max()  # noqa: E731
    checked = 0
    for i in range(16):
        found = model.round_trip(i).scalars()
        if found["stable"]:
            most, least = 10 ** (found["gain_margin_db"] / 20), 10 ** (-found["gain_reduction_db"] / 20)
            r, checked = model.round_trip(i), checked + 1
            assert max(size(r, k) for k in np.geomspace(1.001 * least, most / 1.001, 25)) < 1.0
            assert size(r, 1.001 * most) > 1.0 and size(r, least / 1.001) > 1.0
    assert checked >= 14


@pytest.mark.slow
@pytest.mark.parametrize("name, seconds", [("pid", 8.0), ("lqr", 9.0), ("indi", 5.0)])
def test_simulated_flights_go_unstable_at_the_margins(smooth, name, seconds):
    """Turn gain and delay up and down until a tiny swing grows instead of dying out."""
    loop = loop_of(smooth, DESIGNS[name](smooth))
    expected = limits(smooth, loop, 2.0)
    around = torch.tensor([0.94, 0.98, 1.02, 1.06], dtype=F64)
    gain, delay = torch.ones(12, 1, dtype=F64), torch.zeros(12, 1, dtype=F64)
    for k, (value, _) in enumerate(expected.values()):
        (gain if k < 2 else delay)[4 * k:4 * k + 4, 0] = value * around
    states = fly_frozen(smooth, loop, 2.0, nominal(12, gimbal_gain=gain.expand(-1, 2), control_delay=delay), seconds, tilt=1e-5)
    size = torch.hypot(2.0 * states[:, :, 3], states[:, :, S.OMEGA.start] / 12.0).numpy()
    third = len(size) // 3
    growth = np.log(size[-third:].max(0) / size[third:2 * third].max(0)).reshape(3, 4)
    for (what, (_, direction)), rate in zip(expected.items(), growth):
        assert np.all(direction * np.diff(rate) > 0), (what, rate)
        limit = np.interp(0.0, direction * rate, direction * around.numpy()) * direction
        assert limit == pytest.approx(1.0, abs=0.01), (what, rate)


class Lean(Guidance):
    """A fixed lean about body x."""

    def __init__(self, angle: float):
        super().__init__()
        self.angle = angle

    def forward(self, nav, launch_quat):
        return Reference(quat_exp(nav.omega.new_tensor([[self.angle, 0.0, 0.0]]).expand_as(nav.omega)), torch.zeros_like(nav.omega))


def test_step_response_is_what_the_simulated_rocket_does(smooth):
    lean, loop = math.radians(0.3), loop_of(smooth, DESIGNS["lqr"](smooth))
    predicted = linearize_loop(smooth, loop, [2.0]).step_response(0)
    leaning = ClosedLoop(sensors=loop.sensors, estimator=loop.estimator, guidance=Lean(lean), chain=loop.chain, controller=loop.controller)
    states = fly_frozen(smooth, leaning, 2.0, nominal(1), 0.6)[:, 0].numpy()
    assert 1.1 < states[:, 3].max() * 2 / lean < 1.6, "it overshoots within this time"
    np.testing.assert_allclose(2 * states[:, 3] / lean, predicted["step_tilt"][:61, 0], atol=0.02)
    np.testing.assert_allclose(states[:, S.GIMBAL.stop - 1] / lean, predicted["step_nozzle"][:61, 0], atol=0.02)
    np.testing.assert_allclose(predicted["step_tilt"][:, 1], predicted["step_tilt"][:, 0], atol=1e-3)


# --- filters, black boxes and networks in the loop --------------------------------------------------


class RateDamper(Controller):
    dt = DT

    def forward(self, nav, ref, memory):
        return nozzle_for(-0.1 * nav.omega[:, :2], 2), memory


def test_lag_of_the_gyro_filter_shows_in_the_loop():
    """What the gyro sees passes a first-order low-pass, so the loop through it does too."""
    spec = atlas_spec(backlash_deg=0.0)
    spec.avionics.imu.bandwidth = 15.0
    v, w = atlas(spec=spec), np.array([3.0, 10.0, 30.0])
    exact, filtered = (linearize_loop(v, loop_of(v, RateDamper(), kind), [2.0]).round_trip(0).transfer(w)[:, 0, 0] for kind in ("truth", "noisy"))
    np.testing.assert_allclose(filtered / exact, 1.0 / (1.0 + 1j * w / (2 * math.pi * 15.0)), atol=0.01)


@pytest.mark.parametrize("estimator", ["noisy", "mahony", "ekf"])
def test_every_estimator_can_be_analysed(estimator):
    v = atlas()
    controller = DESIGNS["lqr"](v)
    ideal, real = (loop_analysis(v, controller, EstimatorSpec(type=kind), 2.0, sweep=3) for kind in ("truth", estimator))
    assert real["stable"] and real["sweep_stable"].all()
    # A gyro that is 1 ms late costs about that much, and nothing else in the filters touches the loop.
    assert 0.0 < ideal["delay_margin"] - real["delay_margin"] < 0.0015


class Remembering(Controller):
    """PD control that also minds its last observations, each so little that together they change next to nothing."""

    dt = DT

    def __init__(self, observations: int, gain: float = 1.0):
        super().__init__()
        self.memory_size = 4 * observations
        weights = 1e-3 * torch.randn(self.memory_size, 2, generator=torch.Generator().manual_seed(0), dtype=F64) / math.sqrt(self.memory_size)
        weights[:4] += torch.cat([-0.8 * torch.eye(2, dtype=F64), -0.15 * torch.eye(2, dtype=F64)])
        self.weights = gain * weights

    def forward(self, nav, ref, memory):
        tilt = -quat_error(nav.quat, ref.quat)[:, :2]
        memory = torch.cat([2.0 * tilt, nav.omega[:, :2], memory[:, :-4]], dim=-1)
        return nozzle_for(memory @ self.weights, 2), memory


@pytest.mark.parametrize("estimator", ["mahony", "ekf"])
@pytest.mark.parametrize("observations", [16, 40])
def test_much_memory_does_not_make_a_stable_loop_unstable(smooth, estimator, observations):
    """Behind a filter that keeps the error it started with. Without memory it is the same loop as with it."""
    found = [linearize_loop(smooth, loop_of(smooth, Remembering(n), estimator), [2.0]).round_trip(0).scalars() for n in (1, observations)]
    for name in ("gain_margin_db", "gain_reduction_db", "phase_margin_deg", "disc_margin"):
        assert found[1][name] == pytest.approx(found[0][name], rel=0.01), name
    most = 10 ** (found[1]["gain_margin_db"] / 20)
    verdicts = [linearize_loop(smooth, loop_of(smooth, Remembering(observations, k * most), estimator), [2.0]).round_trip(0).scalars()["stable"] for k in (0.99, 1.01)]
    assert verdicts == [True, False]


@pytest.mark.skipif(COMPILER is None or not FIRMWARE.is_dir(), reason="needs g++ and the firmware sources")
def test_compiled_firmware_is_analysed_like_the_controller_it_is(smooth, tmp_path):
    black_box = FirmwarePid(compile_firmware(tmp_path), 0.8, 0.1, 0.15, DT)
    (ours, theirs) = (linearize_loop(smooth, loop_of(smooth, c), [2.0]).round_trip(0).scalars() for c in (DESIGNS["pid"](smooth), black_box))
    assert theirs["stable"]
    for name in ("gain_margin_db", "gain_reduction_db", "phase_margin_deg", "delay_margin", "disc_margin"):
        assert theirs[name] == pytest.approx(ours[name], rel=2e-3), name


@pytest.mark.parametrize("kind", ["linear", "gru"])
def test_policies_are_analysed_through_their_slope(smooth, kind):
    from ember_sim.learn.policy import ActorNet, PolicyController, build_interface, vehicle_facts
    from ember_sim.spec.training import PolicyNetSpec

    spec = PolicyNetSpec(type=kind, hidden=[12], observations=["attitude_error", "body_rate", "previous_action"])
    interface = build_interface(spec, vehicle_facts(smooth, dt=DT))
    torch.manual_seed(4)
    actor = ActorNet(spec, interface.obs_dim, interface.act_dim).double()
    with torch.no_grad():
        actor.head.weight.mul_(20.0)
    loop = loop_of(smooth, PolicyController(actor, interface))
    _, closed = linearize_loop(smooth, loop, [2.0]).round_trip(0).poles()
    assert np.sum(np.abs(closed) > 0.05) >= 8 and distance(closed, transition_poles(smooth, loop, 2.0), 0.05) < 1e-4


# --- the report ----------------------------------------------------------------------------------


def test_report_is_complete_and_can_be_sent_to_the_browser():
    v = atlas()
    r = loop_analysis(v, DESIGNS["pid"](v), sweep=6)
    json.dumps(json_safe(r), allow_nan=False)
    assert r["open_loop_poles"].shape[1] == r["closed_loop_poles"].shape[1] == 2
    assert r["gain_db"].shape == r["phase_deg"].shape == (len(r["frequency"]), 2)
    assert r["step_tilt"].shape == r["step_nozzle"].shape == (len(r["step_time"]), 2)
    scalars = {"stable", "gain_margin_db", "gain_reduction_db", "phase_margin_deg", "crossover", "delay_margin", "disc_margin", "time"}
    assert {f"sweep_{name}" for name in scalars} < set(r) and all(r[f"sweep_{name}"].shape == (6,) and r[name].shape == () for name in scalars)
    # Without a time it reports the worst moment, which for fixed gains is the peak of the thrust.
    assert r["disc_margin"] == r["sweep_disc_margin"].min() or not r["sweep_stable"].all()
    # The curves belong to the numbers.
    if r["stable"]:
        at = np.interp(r["crossover"], r["frequency"], r["phase_deg"][:, 0])
        assert 180.0 + at == pytest.approx(r["phase_margin_deg"], abs=0.3)


def test_no_control_means_no_stability():
    v = atlas()
    controller = ZeroController()
    r = loop_analysis(v, controller, time=2.0, sweep=2)
    assert not r["stable"] and math.isnan(r["phase_margin_deg"])
    assert r["closed_loop_poles"][0, 0] == pytest.approx(4.58, abs=0.1), "tips over with a time constant of 0.2 s"


def test_single_precision_vehicles_are_analysed_in_double(smooth):
    single = atlas(spec=atlas_spec(backlash_deg=0.0)).to(torch.float32)
    controller = DESIGNS["lqr"](single).to(torch.float32)
    a, b = loop_analysis(single, controller, time=2.0, sweep=2), loop_analysis(smooth, DESIGNS["lqr"](smooth), time=2.0, sweep=2)
    assert controller.table.y.dtype == torch.float32
    assert a["gain_margin_db"] == pytest.approx(b["gain_margin_db"], abs=0.01)
