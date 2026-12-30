"""Model-predictive path integral control: plans are tried out on the simulator itself.

At every tick some hundred copies of the rocket fly the next half second, each with a plan of its own,
and the new plan is the average of all, weighted by ``exp(-cost / temperature)`` (Williams et al.,
"Information-Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving", IEEE
Transactions on Robotics 34(6), 2018). It takes neither gradients nor a linear model. Stops and slew limit
of the servo, the thrust curve and the aerodynamics at large angles count the way the plant has them.
The plant runs as native code (``dynamics.compiled``) where there is a compiler, which needs some seconds
the first time a kind of vehicle is flown.

*Around a regulator.* On its own the Atlas falls over, and an error grows tens of times within the
horizon. Copies that followed a plan of bare commands would mostly show how a rocket tumbles, and their
average would find the right command only after many ticks. Therefore the linear regulator of
``control.lqr`` flies in every copy, and the plan is what is added to its command. In ordinary flight there is
nothing to add: unless a copy does clearly better than the regulator alone, the regulator has the rocket.
Sampling pays off when the servo is too slow for the manoeuvre, and then saves rockets that ``control.mpc``
loses. With the servo of the Atlas it has no advantage.

*Smooth plans.* A plan is a polyline with a knot every few steps, so that few samples cover all that is
worth trying. It is kept for the next tick. Besides variations of the last plan, others compete that are
not random: the last plan as it is, the regulator alone, and the present command of an optional baseline
controller, from where the regulator takes over.

*Reproducible.* The variations are quasi-random, the same at every tick and for every rocket of a batch,
and each comes with its negative. So the average does not move a plan that cannot be improved, commands do
not jitter, and a flight does not depend on what else is in the batch.

*Cost.* That of ``control.mpc``, including the regulator's cost of what comes after the horizon.

*What is not known on board.* The copies are nominal rockets in calm air. How fast it passes sideways is not
known, even if navigation knows the velocity over ground, so at the moment of the tick it does not, as in the
linear models of the other controllers. After a turn from a large angle that is wrong. Everything that turns
the real rocket differently is estimated as a misalignment of the nozzle and given to the copies. See
:class:`~ember_sim.control.mpc.StateObserver`.

*On a Teensy 4.1.* Not like this. One evaluation of the plant takes about 2600 additions and multiplications
and 40 roots, sines and the like, and a tick with 256 samples of 20 steps needs 20480 of them. At 100 Hz that is
more than five billion operations per second, about ten times what 600 MHz can do at best. There would
be time for about ten copies. The regulator inside is no effort, and most of what sampling adds to it at the
limits of the servo ``control.mpc`` finds with about a hundredth of the work.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import torch
from torch import Tensor, nn

from ..core.integrate import rk4_step
from ..core.interp import Table1D
from ..core.math3d import body_axis_w, cross, quat_rotate, quat_rotate_inv
from ..core.params import EpisodeParams
from ..core.state import S
from ..dynamics.compiled import CompiledPlant
from ..dynamics.interfaces import EpisodeContext
from ..spec.control import MppiSpec
from .base import Controller, NavState, Reference
from .linearize import burn_model, delay_taps, nozzle_delay, rows, vertical_flight, with_crossed_axes
from .lqr import riccati
from .mpc import BURN_KNOTS, StateObserver, attitude_cost, cost_to_go, tick_model

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

_STEPS_PER_KNOT = 4     # of the polyline that is a plan
_FAILED = 1e12          # cost of a copy whose state is not finite
_WORTH = 0.05           # fraction by which some copy has to be cheaper than the regulator alone, or the plan is dropped


# --- one step of a copy, in torch operators that also become native code ----------------------------


def _respond(
    x: Tensor, goal: Tensor, rate: Tensor, misaligned: Tensor, gain: Tensor, push: Tensor, waiting: Tensor, numbers: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """What the flight computer of a copy makes of the state ``x`` (n, .) of the plant.

    Args:
        goal, rate: direction (n, 3) in which the nose should point, world, and the body rate (n, 2) that goes with it.
        misaligned: rad (n, 2).
        gain: of the regulator (n, 2 s), for ``dx`` and then for ``dy``.
        push: rad (n, 2), what the plan adds.
        waiting: rad (n, 2 w), commands sent but not arrived, newest first.
        numbers: largest deflection, and cost of the squares of tilt, rate and command (n, 4).

    Returns:
        State (n, s) of the linear model with nozzle angles counted from where the nozzle does nothing,
        command (n, 2) and cost (n, 1).
    """
    limit, per_tilt, per_rate, per_command = numbers.split(1, dim=-1)
    a, b, c = quat_rotate_inv(x[:, S.QUAT], goal).split(1, dim=-1)
    tilt = torch.cat([b, -a], dim=-1) / torch.sqrt((0.5 + 0.5 * c).clamp_min(1e-6))      # as control.pid.tilt_vector
    turning = x[:, S.OMEGA][:, :2] - rate
    parts = [tilt, turning, x[:, S.GIMBAL] + misaligned, x[:, S.GIMBAL_RATE], waiting + misaligned.repeat(1, waiting.shape[1] // 2)]
    state = torch.cat(parts, dim=-1)
    settled = _within(limit, -(gain.unflatten(-1, (2, -1)) * state.unsqueeze(1)).sum(-1) - misaligned)
    command = _within(limit, settled + push)
    total = lambda v: (v * v).sum(-1, keepdim=True)  # noqa: E731
    return state, command, per_tilt * total(tilt) + per_rate * total(turning) + per_command * total(command + misaligned)


def _within(limit: Tensor, angle: Tensor) -> Tensor:
    return torch.minimum(torch.maximum(angle, -limit), limit)


def _send(command: Tensor, waiting: Tensor, taps: tuple[float, ...]) -> tuple[Tensor, Tensor]:
    """What the servo receives during a step at whose beginning ``command`` was sent, and what is under way after it."""
    line = torch.cat([command, waiting], dim=-1)
    return sum(share * line[:, 2 * age:2 * age + 2] for age, share in enumerate(taps)), line[:, : waiting.shape[1]]


def _advance(
    f: Callable[[Tensor, Tensor], Tensor], t: Tensor, x: Tensor, dt: Tensor, goal: Tensor, rate: Tensor, misaligned: Tensor, gain: Tensor, push: Tensor,
    waiting: Tensor, numbers: Tensor, *, taps: tuple[float, ...],
) -> tuple[Tensor, ...]:
    """The next state of the plant, and what the flight computer does there. See :func:`_respond`."""
    x = rk4_step(f, t, x, dt)
    state, command, cost = _respond(x, goal, rate, misaligned, gain, push, waiting, numbers)
    return x, state, cost, *_send(command, waiting, taps)


# --- the copies --------------------------------------------------------------------------------------------


@dataclass
class Situation:
    """Where the copies of each rocket start and what they are to do, at the T instants from step to step."""

    time: Tensor            # (B, T) s since the launch command
    x: Tensor               # (B, n) state of the plant
    goal: Tensor            # (B, T, 3) unit vector along which the nose should point, world
    rate: Tensor            # (B, 2) rad/s, body rate that goes with it
    misaligned: Tensor      # (B, 2) rad
    waiting: Tensor         # (B, 2 w) rad, commands under way, newest first
    gain: Tensor            # (B, T, 2 s) of the regulator


class Rollouts(nn.Module):
    """Flies copies of the nominal rocket ahead of the real one, each under the regulator and a push of its own."""

    def __init__(self, vehicle: "Vehicle", spec: MppiSpec, *, dt: float):
        """
        Args:
            dt: control period, s. The step of the copies is ``spec.dt``, rounded to a multiple of it.
        """
        super().__init__()
        self.dt, self.step, self.steps = dt, dt * max(1, round(spec.dt / dt)), spec.horizon
        delay = nozzle_delay(vehicle)
        self.taps = tuple(delay_taps(delay, self.step).tolist())
        model = tick_model(burn_model(vehicle, BURN_KNOTS), delay, self.step)
        q, r = attitude_cost(model, tilt_max_deg=spec.tilt_max_deg, rate_max_deg_s=spec.rate_max_deg_s, gimbal_max_deg=spec.gimbal_max_deg)
        self.gain = Table1D(model.time, riccati(model.a, model.b, q, r).reshape(len(model.time), -1))
        self.after = Table1D(model.time, cost_to_go(model, q, r)[:-1].reshape(len(model.time), -1))
        self.register_buffer("numbers", torch.tensor([[math.radians(vehicle.gimbal.limit_deg), q[0, 0], q[2, 2], r[0, 0]]], dtype=torch.float64))
        self.register_buffer("under_way", torch.as_tensor(np.kron(_regrouped(delay, dt, self.step), np.eye(2))))

        self.plant = with_crossed_axes(copy.deepcopy(vehicle.plant))
        self.plant.guide = self.plant.environment.gusts = self.plant.environment.turbulence = None      # off the pad, in calm air
        nominal = rows(vertical_flight(vehicle, [0.0]).ctx, [0])        # with the motors lit
        self.register_buffer("episode", nominal.ep.replace(wind_scale=0.0).data)
        self.register_buffer("t_ignite", nominal.t_ignite)
        self.register_buffer("t_deploy", nominal.t_deploy)
        self.register_buffer("fill_time", nominal.fill_time)
        self._native: CompiledPlant | None = None

    @property
    def native(self) -> CompiledPlant:
        """The plant as native code, for the precision and the device the plant has now."""
        if self._native is None:
            self._native = CompiledPlant(self.plant, background=False)
        return self._native

    def _apply(self, *args: Any, **kwargs: Any) -> "Rollouts":      # the way of nn.Module to another precision or device
        self._native = None
        return super()._apply(*args, **kwargs)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_native": None}       # it cannot be copied, but it is quickly found again

    def assess(self, nav: NavState, ref: Reference, servo: Tensor, misaligned: Tensor) -> Situation:
        """The present situation, with the memory ``servo`` of a :class:`~ember_sim.control.linearize.ServoObserver`."""
        sideways = torch.zeros_like(misaligned)     # where it is does not matter, and how fast the air passes is not known
        others = servo.new_zeros(len(servo), self.plant.layout.dim - S.BASE)
        x = torch.cat([sideways, nav.altitude, nav.quat, sideways, nav.velocity[:, 2:3], nav.omega, servo[:, :4], others], dim=-1)
        ahead = self.step * torch.arange(self.steps + 1, device=nav.time.device, dtype=nav.time.dtype)
        nose = body_axis_w(ref.quat)
        turning = cross(quat_rotate(nav.quat, ref.omega), nose)
        goal = nn.functional.normalize(nose.unsqueeze(1) + ahead.unsqueeze(-1) * turning.unsqueeze(1), dim=-1)
        time = nav.time + ahead
        gain = self.gain(time).unflatten(0, time.shape)
        return Situation(time, x, goal, ref.omega[:, :2], misaligned, servo[:, 4:] @ self.under_way, gain)

    def regulated(self, now: Situation) -> Tensor:
        """The command (B, 2) of the regulator alone, rad."""
        none = torch.zeros_like(now.rate)
        return _respond(now.x, now.goal[:, 0], now.rate, now.misaligned, now.gain[:, 0], none, now.waiting, self.numbers.expand(len(none), -1))[1]

    def forward(self, now: Situation, pushes: Tensor) -> Tensor:
        """Costs (B, K) of the plans that add ``pushes`` (B, K, T, 2), rad, at the beginnings of the steps."""
        b, k = pushes.shape[:2]
        x, rate, misaligned, waiting, *over_time = (v.repeat_interleave(k, dim=0) for v in (
            now.x, now.rate, now.misaligned, now.waiting, now.time.unsqueeze(-1), now.goal, now.gain))
        times, goals, gains, pushes = (v.unbind(1) for v in (*over_time, pushes.flatten(0, 1)))
        numbers, ctx = self.numbers.expand(b * k, -1), self._context(misaligned)
        _, command, total = _respond(x, goals[0], rate, misaligned, gains[0], pushes[0], waiting, numbers)
        arriving, waiting = _send(command, waiting, self.taps)
        for j in range(1, self.steps + 1):
            inputs = times[j - 1], x, self.step, goals[j], rate, misaligned, gains[j], pushes[j], waiting, numbers
            x, state, cost, arriving, waiting = self.native.run(_advance, inputs, self._input(arriving), ctx, taps=self.taps)
            total = total + (cost if j < self.steps else 0.0)
        state, after = state.unflatten(0, (b, k)), self.after(now.time[:, -1:]).unflatten(-1, (state.shape[1], -1))
        return (total.unflatten(0, (b, k)).squeeze(-1) + ((state @ after) * state).sum(-1)).nan_to_num(nan=_FAILED, posinf=_FAILED)

    def next_rate(self, now: Situation, arriving: Tensor) -> Tensor:
        """Body rate (B, 2) of the nominal rocket at the next tick, if the servo receives ``arriving`` (B, 2) until then."""
        after = self.native.step(now.time[:, :1], now.x, self._input(arriving), self._context(now.misaligned), self.dt)
        return after[:, S.OMEGA][:, :2]

    def _input(self, nozzle: Tensor) -> Tensor:
        others = self.plant.controls.dim - 2
        return torch.cat([nozzle, nozzle.new_zeros(len(nozzle), others)], dim=-1) if others else nozzle

    def _context(self, misaligned: Tensor) -> EpisodeContext:
        """``misaligned`` is an angle of the servos, and has the zero in it that the vehicle file knows of."""
        n, servo = len(misaligned), self.plant.servo
        ep = EpisodeParams(self.episode.expand(n, -1)).replace(gimbal_bias=misaligned * servo.travel - servo.zero)
        return EpisodeContext(ep, self.t_ignite.expand(n, -1), misaligned.new_zeros(n, 1), self.t_deploy.expand(n, -1), self.fill_time.expand(n, -1))


def _regrouped(delay: float, fine: float, coarse: float) -> np.ndarray:
    """(p, q) weights that make the commands under way at the step ``coarse`` out of those at the step ``fine``.

    Both are ordered from the newest to the oldest. Each of the q commands is the average of what arrives in its time.
    """
    ends = [np.clip(delay - step * np.arange(len(delay_taps(delay, step))), 0.0, None) for step in (fine, coarse)]
    a, b = ends[0][:, None], ends[1][None, :]
    overlap = np.clip(np.minimum(a[:-1], b[:, :-1]) - np.maximum(a[1:], b[:, 1:]), 0.0, None)
    return overlap / overlap.sum(axis=0)


# --- the controller ------------------------------------------------------------------------------------------


class MppiController(Controller):
    """The memory is (state observer, knots of the plan, memory of the baseline).

    Gradients flow through the regulator only. The plan counts as given, because an average over samples is
    a poor thing to differentiate.
    """

    def __init__(self, rollouts: Rollouts, observer: StateObserver, spec: MppiSpec, *, dt: float, channels: int = 2, baseline: Controller | None = None):
        """
        Args:
            baseline: another controller for the same rocket and control period, whose command competes with the
                plans. A good one helps when the last plan is no longer of use, a bad one does no harm.
        """
        super().__init__()
        if baseline is not None and abs(baseline.dt - dt) > 1e-9:
            raise ValueError(f"the baseline controller was designed for {1 / baseline.dt:.4g} Hz, but the flight computer runs at {1 / dt:.4g} Hz")
        self.dt, self.channels, self.temperature = dt, channels, spec.temperature
        self.rollouts, self.observer, self.baseline = rollouts, observer, baseline
        knots = np.linspace(0.0, rollouts.steps * rollouts.step, max(3, round(rollouts.steps / _STEPS_PER_KNOT) + 1))
        # Between two steps of the copies the real flight computer goes on along the polyline, so they get the mean.
        held = np.arange(0.0, rollouts.step - 0.5 * dt, dt).mean()
        self.register_buffer("basis", _polyline(knots, rollouts.step * np.arange(rollouts.steps + 1) + held))
        self.register_buffer("later", _polyline(knots, knots + dt))
        pairs = max(1, (spec.samples - 2 - (baseline is not None)) // 2)
        uniform = torch.quasirandom.SobolEngine(2 * len(knots), scramble=True, seed=0).draw(pairs, dtype=torch.float64)
        noise = math.radians(spec.noise_deg) * torch.special.ndtri(uniform.clamp(1e-6, 1.0 - 1e-6)).unflatten(-1, (-1, 2))
        self.register_buffer("noise", torch.cat([noise, -noise]))
        self.sizes = [observer.memory_size, 2 * len(knots), baseline.memory_size if baseline is not None else 0]
        self.memory_size = sum(self.sizes)

    @classmethod
    def from_spec(cls, spec: MppiSpec, vehicle: "Vehicle", *, dt: float, baseline: Controller | None = None) -> "MppiController":
        observer = StateObserver.of(vehicle, burn_model(vehicle, BURN_KNOTS), dt, bandwidth=spec.disturbance_bandwidth)
        return cls(Rollouts(vehicle, spec, dt=dt), observer, spec, dt=dt, channels=vehicle.plant.controls.dim, baseline=baseline)

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        seen, plan, theirs = memory.split(self.sizes, dim=-1)
        servo, limit = self.observer.servo, self.observer.servo.limit
        _, misaligned = self.observer(nav, ref, seen)
        now = self.rollouts.assess(nav, ref, seen[:, : servo.memory_size], misaligned)
        regulated = self.rollouts.regulated(now)
        with torch.no_grad():
            others = []
            if self.baseline is not None:
                wish, theirs = self.baseline(nav, ref, theirs)
                others.append(wish[:, :2].clamp(-limit, limit) - regulated)
            plan = self._improved(now, self.later @ plan.unflatten(-1, (-1, 2)), others).clamp(-2.0 * limit, 2.0 * limit)
        command = (regulated + plan[:, 0]).clamp(-limit, limit)
        with torch.no_grad():
            sent = torch.cat([command, seen[:, 4:servo.memory_size]], dim=-1)
            expected = self.rollouts.next_rate(now, (sent.unflatten(-1, (-1, 2)) * servo.taps).sum(1))
        seen = self.observer.remember(nav, misaligned, command, expected, seen)
        idle = command.new_zeros(command.shape[0], self.channels - 2)
        return torch.cat([command, idle], dim=-1), torch.cat([seen, plan.flatten(1), theirs], dim=-1)

    def _improved(self, now: Situation, plan: Tensor, others: list[Tensor]) -> Tensor:
        """The new plan, from ``plan`` (B, M, 2), variations of it, no plan at all, and plans that begin with ``others`` (B, 2)."""
        rivals = [plan, torch.zeros_like(plan), *(nn.functional.pad(first.unsqueeze(1), (0, 0, 0, plan.shape[1] - 1)) for first in others)]
        candidates = torch.cat([torch.stack(rivals, dim=1), plan.unsqueeze(1) + self.noise], dim=1)
        costs = self.rollouts(now, self.basis @ candidates)
        least = costs.amin(1, keepdim=True)
        spread = costs.mean(1, keepdim=True) - least
        weights = torch.softmax((least - costs) / (self.temperature * spread + 1e-9), dim=1)
        worthwhile = least < (1.0 - _WORTH) * costs[:, 1:2]
        return worthwhile.unsqueeze(-1) * (weights[:, :, None, None] * candidates).sum(1)


def _polyline(knots: np.ndarray, at: np.ndarray) -> Tensor:
    """(T, M) weights of the values at the ``knots`` in a polyline at the times ``at``, constant beyond its ends."""
    return torch.as_tensor(np.stack([np.interp(at, knots, one) for one in np.eye(len(knots))], axis=1))
