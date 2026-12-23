"""Time-varying linear-quadratic regulator along the nominal flight.

Thrust, mass and airspeed change so much during a burn that one set of gains is a compromise. The
regulator is designed on the linear model of every control tick instead. It minimises

    sum over ticks of  (tilt / a)^2 + (rate / b)^2 + (integral / c)^2 + (command / d)^2

with the acceptable values a, b, c, d of :class:`~ember_sim.spec.control.LqrSpec` (Bryson's rule),
by the discrete Riccati recursion, backwards from the end of the burn. What comes after that is
charged as if the last instant went on forever. Without such a charge the gains would fade out
where the rocket is fastest and least stable.

Delay and servo lag have already committed the nozzle when a tick begins, so what they hold is part
of the state: the commands under way, which the computer knows, and the deflection, which it works
out with a :class:`~ember_sim.control.linearize.ServoObserver`. With them the regulator answers to
where the nozzle is going, not only to what the rocket does already.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg
import torch
from torch import Tensor

from ..core.interp import Table1D
from ..spec.control import LqrSpec
from .base import Controller, NavState, Reference
from .linearize import ATTITUDE, INTEGRAL, RATE, LinearModel, ServoObserver, burn_model, nozzle_delay
from .pid import tilt_vector

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle


class LqrController(Controller):
    """``command = -K(t) z``, where ``z`` is the tilt, the body rate, the integral of the tilt, and
    with an observer also the servo state and the commands under way.

    The memory is the integral (rad s) followed by the memory of the observer.
    """

    def __init__(self, times: np.ndarray, gains: np.ndarray, *, integral_limit: float, dt: float, channels: int = 2, observer: ServoObserver | None = None):
        """
        Args:
            times: (N,) s since the launch command.
            gains: (N, 2, n) for the n states named by ``self.states``.
            integral_limit: rad s, where the integral stops.
        """
        super().__init__()
        self.dt, self.channels, self.integral_limit, self.observer = dt, channels, integral_limit, observer
        self.states = fed_back(observer)
        self.memory_size = len(self.states) - 4
        self.table = Table1D(times, gains.reshape(len(times), 2 * len(self.states)))

    @classmethod
    def from_spec(cls, spec: LqrSpec, vehicle: "Vehicle", *, dt: float) -> "LqrController":
        model = burn_model(vehicle, spec.knots)
        delay = nozzle_delay(vehicle) if spec.include_actuator else 0.0
        observer = ServoObserver(model, vehicle.gimbal, dt=dt, delay=delay) if spec.include_actuator else None
        return cls(model.time, design(model, spec, fed_back(observer), dt=dt, delay=delay), integral_limit=math.radians(spec.integral_max_deg_s),
                   dt=dt, channels=vehicle.plant.controls.dim, observer=observer)

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        tilt = tilt_vector(nav, ref)
        z = torch.cat([tilt, (nav.omega - ref.omega)[:, :2], memory], dim=-1)
        command = -(self.table(nav.time).unflatten(-1, (2, -1)) @ z.unsqueeze(-1)).squeeze(-1)
        after = [(memory[:, :2] + self.dt * tilt).clamp(-self.integral_limit, self.integral_limit)]
        if self.observer is not None:
            after.append(self.observer(command, memory[:, 2:]))
        idle = command.new_zeros(command.shape[0], self.channels - 2)
        return torch.cat([command, idle], dim=-1), torch.cat(after, dim=-1)

    def gain_schedule(self) -> dict[str, np.ndarray]:
        """Gains against ``time`` (s since the launch command), for plots.

        ``kp``, ``ki`` and ``kd`` mean the same as in the PID: nozzle angle per tilt, per integral of
        the tilt and per body rate, positive when they right the rocket. The others are the share of
        the deflection, its rate and the commands under way that the next command takes back.
        """
        gains = self.table.y.cpu().numpy().reshape(-1, 2, len(self.states))
        names = {"attitude_x": "kp", "integral_x": "ki", "rate_x": "kd"}
        names.update({state: f"k_{state[:-2]}" for state in self.states[6:] if state.endswith("_y")})
        return {"time": self.table.axis.x.cpu().numpy(), **{name: gains[:, 1, self.states.index(state)] for state, name in names.items()}}


def fed_back(observer: ServoObserver | None) -> tuple[str, ...]:
    """Names of the states a regulator with this observer acts on, in the order of its gains."""
    return ATTITUDE + RATE + INTEGRAL + (observer.states if observer else ())


def design(model: LinearModel, spec: LqrSpec, states: tuple[str, ...], *, dt: float, delay: float) -> np.ndarray:
    """Feedback gains (N, 2, n) at the instants of the continuous ``model``, for the given states.

    States without influence, such as the rate of a first-order servo, get zero gains.
    """
    ticks = model.time[0] + dt * np.arange(math.ceil((model.time[-1] - model.time[0]) / dt) + 1)
    body = model if spec.include_actuator else model.with_instant_servo()
    step = body.keep([s for s in body.states if s in states]).at(ticks).discrete(dt)
    if spec.integral_max_deg_s > 0:
        step = step.with_integral()
    step = step.with_delay(delay)
    driven = np.any(step.b != 0.0, axis=(0, 2)) | np.any(step.a * (1.0 - np.eye(len(step.states))) != 0.0, axis=(0, 2))
    step = step.keep([s for s, d in zip(step.states, driven) if d])

    acceptable = {
        **dict.fromkeys(ATTITUDE, spec.tilt_max_deg), **dict.fromkeys(RATE, spec.rate_max_deg_s), **dict.fromkeys(INTEGRAL, spec.integral_max_deg_s)}
    weights = [math.radians(acceptable[s]) ** -2 if s in acceptable else 0.0 for s in step.states]
    found = riccati(step.a, step.b, dt * np.diag(weights), dt * math.radians(spec.gimbal_max_deg) ** -2 * np.eye(2))
    gains = np.zeros((len(model.time), 2, len(states)))
    for i, state in enumerate(step.states):
        for axis in range(2):
            gains[:, axis, states.index(state)] = np.interp(model.time, ticks, found[:, axis, i])
    return gains


def riccati(a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Gains (T, m, n) that minimise the sum of ``x'q x + u'r u`` for ``x[k+1] = a[k] x[k] + b[k] u[k]``,
    where the last step repeats forever after the T given ones."""
    cost = scipy.linalg.solve_discrete_are(a[-1], b[-1], q, r)
    gains = np.empty((len(a), b.shape[2], a.shape[1]))
    for k in range(len(a) - 1, -1, -1):
        bp = b[k].T @ cost
        gains[k] = np.linalg.solve(r + bp @ b[k], bp @ a[k])
        cost = q + a[k].T @ cost @ (a[k] - b[k] @ gains[k])
        cost = 0.5 * (cost + cost.T)
    return gains

