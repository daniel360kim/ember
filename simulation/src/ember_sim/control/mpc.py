"""Model-predictive attitude control that knows what the nozzle cannot do.

At every tick the controller plans the nozzle commands of the next half second and sends the first
one. The plan minimises

    sum over ticks of  (tilt / a)^2 + (rate / b)^2 + (command / c)^2,  plus the cost of what comes after,

with the acceptable values a, b, c of :class:`~ember_sim.spec.control.MpcSpec`, on the linear model of the
nominal climb (``control.linearize``). It sees changes of thrust, mass and airspeed coming. What comes
after the horizon is charged as the regulator of ``control.lqr`` would leave it, so as long as no limit is
touched the plan is that of the regulator. Every command has two limits:

* It stays between the stops of the gimbal.
* When it arrives, it is no further ahead of the nozzle than the servo can follow at its slew limit. With
  a larger lead the nozzle would turn no faster, but the plan would believe that it did.

*Delay.* Commands under way and the place of the nozzle, which no sensor reports, belong to the state
from which the plan starts. :class:`StateObserver` works them out.

*Disturbances.* Whatever turns the rocket without being in the model, such as a crooked motor, wind or an
offset centre of gravity, is booked as a misalignment of the nozzle: a constant angle on top of its
deflection. Counted from where the nozzle does nothing, deflections and commands obey the undisturbed
model, and only the stops have moved. Zero is then where the cost wants the command to rest, and that is
where the real one cancels the disturbance. A constant disturbance therefore leaves no tilt. The estimate
is half a second late, so after a short and strong gust the rocket swings further to the other side than
with a regulator that forgets.

*Solving.* With the motion eliminated, a plan is a vector ``v`` of commands with a quadratic cost, and
everything that has limits is ``y = a v + c``. The best plan without limits is a linear function of the
state. If it keeps the limits, it is the answer. If not, the alternating direction method of multipliers
(Boyd et al., "Distributed Optimization and Statistical Learning via the Alternating Direction Method of
Multipliers", Foundations and Trends in Machine Learning 3(1), 2011) finds the cheapest plan that does. A
step of it is one product with a matrix prepared at design time and one clamp. It starts from the best
plan without limits at every tick, and not from the plan of the last one. That sounds wasteful but is
more accurate after ten iterations and later, because multipliers that are no longer true fade slowly.

*On a Teensy 4.1.* For the Atlas and the default horizon the plan has 50 commands and 100 quantities with
limits. A tick takes 1200 multiply-adds when no limit is in the way, and 10000 more for each iteration
when one is. At 600 MHz and two to three cycles for each in single precision, 30 iterations are one to
two milliseconds and ten, which are nearly as good, a third of that. This is fine at 100 Hz, but not at the
1 kHz at which the firmware runs its control loop now. The matrices take 3.6 MB, which fits the flash.
The memory only has to hold the 40 kB in use. Computing them needs this simulator, so they would have
to be uploaded for each rocket and motor.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg
import torch
from torch import Tensor, nn

from ..core.interp import Table1D
from ..spec.control import MpcSpec
from .base import Controller, NavState, Reference
from .linearize import ATTITUDE, RATE, SERVO, LinearModel, ServoObserver, burn_model, nozzle_delay, steered_window, vertical_flight
from .lqr import riccati
from .pid import nozzle_for, tilt_vector

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

BURN_KNOTS = 40         # linearisation points along the burn
_SPACING = 0.04         # s between the instants for which planning is prepared
_WEAKEST = 0.25         # least authority from which a misalignment is inferred, over its average in the burn
_PENALTIES = 1.0, 3.0   # of ADMM on commands and on leads, over the weight of a command in the cost
_RELAXATION = 1.6       # of ADMM: 1 is the plain method, and it converges below 2


# --- what a controller has to work out about the rocket -----------------------------------------------


class StateObserver(nn.Module):
    """The state of the linear model at each tick, and the misalignment of the nozzle.

    Tilt and body rate come from navigation, the servo from a :class:`ServoObserver`. The misalignment
    is learnt from the body rate. What the last tick changed in it beyond what the controller expected
    would be explained by a nozzle that is off by so much over the authority, and a share of that is
    added to the estimate, so that noise averages out. Nothing is learnt before the rocket is free to turn.

    The memory is (servo observer, misalignment, body rate expected now, 1 if there is one).
    """

    def __init__(self, model: LinearModel, steps: LinearModel, servo: ServoObserver, *, release: float, bandwidth: float):
        """
        Args:
            model: continuous model of the burn.
            steps: the same from tick to tick, from :func:`tick_model`.
            release: s since the launch command, when the rocket is free to turn.
            bandwidth: rad/s, with which the misalignment is learnt. More of it costs delay margin.
        """
        super().__init__()
        self.servo, self.release = servo, release
        self.memory_size = servo.memory_size + 5
        self.share = 1.0 - math.exp(-bandwidth * steps.dt)
        nozzle = [[re.fullmatch(rf"(gimbal|pending\d+)_{axis}", name) is not None for name in steps.states] for axis in "xy"]
        self.register_buffer("nozzle", torch.as_tensor(nozzle, dtype=torch.float64))     # (2, n) which states are nozzle angles
        rate = steps.index(RATE)
        change = np.concatenate([steps.a[:, rate], steps.b[:, rate]], axis=2)
        change[:, [0, 1], rate] -= 1.0
        authority = model.at(steps.time).authority()
        authority = np.maximum(authority, _WEAKEST * authority.mean(axis=0))
        self.change = Table1D(steps.time, change.reshape(len(change), -1))
        self.angle_per_rate = Table1D(steps.time, 1.0 / (steps.dt * authority))

    @classmethod
    def of(cls, vehicle: "Vehicle", model: LinearModel, dt: float, *, bandwidth: float) -> "StateObserver":
        """For a controller with the period ``dt`` and the continuous ``model`` of the burn of ``vehicle``."""
        delay = nozzle_delay(vehicle)
        servo = ServoObserver(model, vehicle.gimbal, dt=dt, delay=delay)
        return cls(model, tick_model(model, delay, dt), servo, release=release_time(vehicle, dt), bandwidth=bandwidth)

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        """The state (B, n), with nozzle angles counted from where the nozzle does nothing, and the misalignment (B, 2), rad."""
        servo, misaligned, expected, running = memory.split([self.servo.memory_size, 2, 2, 1], dim=-1)
        rate = nav.omega[:, :2]
        unexplained = running * (rate - expected) * self.angle_per_rate(nav.time)
        misaligned = (misaligned + self.share * nozzle_for(unexplained, 2)).clamp(-self.servo.limit, self.servo.limit)
        state = torch.cat([tilt_vector(nav, ref), rate - ref.omega[:, :2], servo], dim=-1)
        return state + misaligned @ self.nozzle, misaligned

    def expected_rate(self, nav: NavState, state: Tensor, misaligned: Tensor, command: Tensor) -> Tensor:
        """Body rate (B, 2) at the next tick by the linear model, if ``command`` (B, 2) is sent now, rad/s."""
        change = self.change(nav.time).unflatten(-1, (2, -1))
        return nav.omega[:, :2] + (change @ torch.cat([state, command + misaligned], dim=-1).unsqueeze(-1)).squeeze(-1)

    def remember(self, nav: NavState, misaligned: Tensor, command: Tensor, expected: Tensor, memory: Tensor) -> Tensor:
        """Memory for the next tick, at which the body rate ``expected`` (B, 2) would confirm the misalignment."""
        free = (nav.time >= self.release).to(expected.dtype)
        servo = self.servo(command, memory[:, : self.servo.memory_size])
        return torch.cat([servo, misaligned, expected, free], dim=-1)


def release_time(vehicle: "Vehicle", dt: float) -> float:
    """When the nominal rocket has left its pad or rail, s since the launch command. Infinite if the motor burns out before."""
    guide = vehicle.plant.guide
    if guide is None:
        return 0.0
    times = np.arange(0.0, steered_window(vehicle)[1], dt)
    height = vertical_flight(vehicle, times).state[:, 2].numpy()
    left = np.append(height - height[0] > guide.length + 1e-4, True)
    return float(np.append(times, np.inf)[np.argmax(left)])


def tick_model(model: LinearModel, delay: float, dt: float, beyond: int = 0) -> LinearModel:
    """The attitude motion from tick to tick, with the servo and the commands under way, over the burn and ``beyond``
    ticks more, for which the last instant is repeated."""
    count = math.ceil((model.time[-1] - model.time[0]) / dt) + 1 + beyond
    steps = model.keep(ATTITUDE + RATE + SERVO).at(model.time[0] + dt * np.arange(count)).discrete(dt).with_delay(delay)
    # A first-order servo has no rate: nothing drives that state, and as a constant it would keep the Riccati
    # equation from having a solution.
    others = steps.a * (1.0 - np.eye(len(steps.states)))
    inert = ~np.any(others != 0.0, axis=(0, 2)) & ~np.any(steps.b != 0.0, axis=(0, 2))
    return replace(steps, a=np.where(np.diag(inert), 0.0, steps.a))


# --- planning, prepared at design time ------------------------------------------------------------------


def attitude_cost(steps: LinearModel, *, tilt_max_deg: float, rate_max_deg_s: float, gimbal_max_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Weights ``q`` (n, n) and ``r`` (2, 2) of the cost ``x'q x + u'r u`` of a tick, by Bryson's rule."""
    acceptable = np.radians([tilt_max_deg] * 2 + [rate_max_deg_s] * 2 + [math.inf] * (len(steps.states) - 4))
    return steps.dt * np.diag(acceptable**-2.0), steps.dt * math.radians(gimbal_max_deg) ** -2 * np.eye(2)


def cost_to_go(steps: LinearModel, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """(T + 1, n, n) matrices ``p`` of the cost ``x'p x`` still to come before each tick and after the last, if all
    commands are the best ones. The last step repeats forever, as in :func:`~ember_sim.control.lqr.riccati`."""
    costs = [scipy.linalg.solve_discrete_are(steps.a[-1], steps.b[-1], q, r)]
    for a, b, gain in zip(steps.a[::-1], steps.b[::-1], riccati(steps.a, steps.b, q, r)[::-1]):
        closed = a - b @ gain
        costs.append(q + gain.T @ r @ gain + closed.T @ costs[-1] @ closed)
    return np.stack(costs[::-1])


@dataclass(frozen=True)
class PlanningProblem:
    """What a plan costs and what limits it, at N instants, as a quadratic program for the commands.

    From the state ``z``, the plan ``v`` costs ``v'h v / 2 + (f z)'v`` and a constant. Limits hold for
    ``y = a v + c z``: first the commands themselves, step by step and (x, y) in each, then their leads over the
    nozzle at the moment they arrive.
    """

    time: np.ndarray            # (N,) s since the launch command
    h: np.ndarray               # (N, k, k)
    f: np.ndarray               # (N, k, n)
    a: np.ndarray               # (N, m, k)
    c: np.ndarray               # (N, m, n)
    weight: float               # of a command in the cost, 1/rad^2

    def unlimited(self) -> np.ndarray:
        """(N, m, n) what ``y`` is under the best plan without limits, for each state."""
        return self.c - self.a @ np.linalg.solve(self.h, self.f)

    def response(self, penalties: np.ndarray) -> np.ndarray:
        """(N, m, m) how ``y`` answers when deviations ``e`` from a target cost ``e' diag(penalties) e / 2`` on top.

        The best plan is then off its unlimited ``y`` by this matrix times what the target is off.
        """
        pull = self.a.transpose(0, 2, 1) * penalties
        return self.a @ np.linalg.solve(self.h + pull @ self.a, pull)


def planning_problem(steps: LinearModel, spec: MpcSpec, instants: np.ndarray, *, hold: int, delay: float, leads: bool) -> PlanningProblem:
    """The program for plans that start at the ticks ``instants`` of ``steps``, which has to go a horizon further.

    Args:
        steps: from :func:`tick_model`.
        hold: ticks for which a plan keeps each of its commands.
        delay: s until a command arrives at the servo.
        leads: whether the leads of the commands have limits.
    """
    n, k, count, ticks = len(steps.states), 2 * spec.horizon, len(instants), spec.horizon * hold
    q, r = attitude_cost(steps, tilt_max_deg=spec.tilt_max_deg, rate_max_deg_s=spec.rate_max_deg_s, gimbal_max_deg=spec.gimbal_max_deg)
    charges = [q] * ticks + [cost_to_go(steps, q, r)[instants + ticks]]
    h, f = np.tile(hold * r[0, 0] * np.eye(k), (count, 1, 1)), np.zeros((count, k, n))
    # The state j ticks on is from_state z + from_plan v, and so is the nozzle in it.
    from_state, from_plan, nozzle = np.tile(np.eye(n), (count, 1, 1)), np.zeros((count, n, k)), []
    for j, charge in enumerate(charges):
        pull = from_plan.transpose(0, 2, 1) @ charge
        h, f = h + pull @ from_plan, f + pull @ from_state
        nozzle.append([x[:, steps.index(SERVO[:2])] for x in (from_plan, from_state)])
        if j < ticks:
            a, now = steps.a[instants + j], 2 * (j // hold)
            from_state, from_plan = a @ from_state, a @ from_plan
            from_plan[:, :, now:now + 2] += steps.b[instants + j]

    commands = np.tile(np.eye(k), (count, 1, 1))
    a, c = [commands], [np.zeros((count, k, n))]
    whole = math.floor(delay / steps.dt + 1e-9)
    part = delay / steps.dt - whole
    for first in range(0, k if leads else 0, 2):
        j = first // 2 * hold + whole
        if j < ticks:
            on_arrival = [(1.0 - part) * before + part * after for before, after in zip(nozzle[j], nozzle[j + 1])]
            a.append(commands[:, first:first + 2] - on_arrival[0])
            c.append(-on_arrival[1])
    return PlanningProblem(steps.time[instants], 0.5 * (h + h.transpose(0, 2, 1)), f, np.concatenate(a, axis=1), np.concatenate(c, axis=1), hold * r[0, 0])


# --- the controller ----------------------------------------------------------------------------------------


class MpcController(Controller):
    """The memory is that of the :class:`StateObserver`."""

    def __init__(self, problem: PlanningProblem, observer: StateObserver, *, iterations: int, dt: float, channels: int = 2):
        """
        Args:
            iterations: of the solver, when a limit is in the way.
        """
        super().__init__()
        self.dt, self.channels, self.observer, self.iterations = dt, channels, observer, iterations
        self.memory_size = observer.memory_size
        count, self.quantities, self.commands = problem.a.shape
        parts = [self.commands, self.quantities - self.commands]        # commands and leads
        transposed = lambda matrices: matrices.transpose(0, 2, 1).reshape(count, -1)  # noqa: E731
        self.unlimited = Table1D(problem.time, transposed(problem.unlimited()))
        self.response = Table1D(problem.time, transposed(problem.response(problem.weight * np.repeat(_PENALTIES, parts))))
        self.register_buffer("span", torch.as_tensor(np.repeat([observer.servo.limit, observer.servo.reach], parts)))
        # The misalignment moves the limits of the commands, but not those of the leads.
        self.register_buffer("moved", torch.as_tensor(np.tile(np.eye(2), self.quantities // 2) * np.repeat([1.0, 0.0], parts)))

    @classmethod
    def from_spec(cls, spec: MpcSpec, vehicle: "Vehicle", *, dt: float) -> "MpcController":
        """A plan keeps each command for ``spec.dt``, rounded to ticks."""
        model, delay, hold = burn_model(vehicle, BURN_KNOTS), nozzle_delay(vehicle), max(1, round(spec.dt / dt))
        observer = StateObserver.of(vehicle, model, dt, bandwidth=spec.disturbance_bandwidth)
        steps = tick_model(model, delay, dt, beyond=spec.horizon * hold)
        last = len(steps.time) - 1 - spec.horizon * hold
        instants = np.unique(np.append(np.arange(0, last, max(1, round(_SPACING / dt))), last))
        leads = observer.servo.reach < 2.0 * observer.servo.limit       # which is as far as a lead can get
        problem = planning_problem(steps, spec, instants, hold=hold, delay=delay, leads=leads)
        return cls(problem, observer, iterations=spec.iterations, dt=dt, channels=vehicle.plant.controls.dim)

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        state, misaligned = self.observer(nav, ref, memory)
        unlimited, middle = _times(state, self._at(nav.time, self.unlimited)), misaligned @ self.moved
        command = self._first(self._planned(nav.time, unlimited, middle - self.span, middle + self.span), misaligned)
        expected = self.observer.expected_rate(nav, state, misaligned, command)
        idle = command.new_zeros(command.shape[0], self.channels - 2)
        return torch.cat([command, idle], dim=-1), self.observer.remember(nav, misaligned, command, expected, memory)

    def _planned(self, time: Tensor, unlimited: Tensor, low: Tensor, high: Tensor) -> Tensor:
        """The quantities with limits (B, m) under the best plan. Only rows with a limit in the way are solved."""
        rows = ((unlimited < low) | (unlimited > high)).any(dim=-1).nonzero()[:, 0]
        if not len(rows):
            return unlimited
        found = within_limits(unlimited[rows], self._at(time[rows], self.response), low[rows], high[rows], self.iterations)
        return unlimited.index_put((rows,), found)

    def _at(self, time: Tensor, table: Table1D) -> Tensor:
        """Matrix from a table: one for each row, or a single one if all rows are at the same time. A batch of flights
        usually is, and one product with one matrix is many times faster."""
        if bool((time == time[0]).all()):
            return table(time[:1])[0].unflatten(-1, (-1, self.quantities))
        return table(time).unflatten(-1, (-1, self.quantities))

    def _first(self, planned: Tensor, misaligned: Tensor) -> Tensor:
        """The first command of a plan, brought back within limits that the solver has not quite met yet."""
        command, lead = planned[:, :2], planned[:, self.commands:self.commands + 2]
        if lead.shape[1]:
            reach = self.observer.servo.reach
            command = command + lead.clamp(-reach, reach) - lead
        return (command - misaligned).clamp(-self.observer.servo.limit, self.observer.servo.limit)


def within_limits(unlimited: Tensor, response: Tensor, low: Tensor, high: Tensor, iterations: int) -> Tensor:
    """The quantities (B, m) under the cheapest plan that keeps their limits, by the alternating direction method of multipliers.

    Two copies of the quantities with limits are brought to agree. ``planned`` belongs to a plan and is
    pulled toward the other copy, ``kept`` keeps the limits. The iteration is written for ``point``, the sum of
    ``kept`` and the multipliers, because clamping it gives back both.

    Args:
        unlimited: (B, m) the quantities under the best plan without limits.
        response: (m, m) or (B, m, m), the transpose of :meth:`PlanningProblem.response`.
    """
    point = unlimited
    for _ in range(iterations):
        kept = point.clamp(low, high)
        planned = unlimited + _times(2.0 * kept - point - unlimited, response)
        point = point + _RELAXATION * (planned - kept)
    return planned


def _times(x: Tensor, matrix: Tensor) -> Tensor:
    """Rows (B, n) times one matrix (n, m), or times one for each row (B, n, m)."""
    return (x.unsqueeze(-2) @ matrix).squeeze(-2)
