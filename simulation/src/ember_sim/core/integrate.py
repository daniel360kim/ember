"""Fixed-step integrators for differentiable rollouts.

The adaptive integrator with event location used for flight analysis lives in ``sim``.
"""

from __future__ import annotations

from typing import Callable

from torch import Tensor

from .state import StateLayout

Rhs = Callable[[Tensor, Tensor], Tensor]


def euler_step(f: Rhs, t: Tensor, x: Tensor, dt: float | Tensor) -> Tensor:
    return StateLayout.project(x + dt * f(t, x))


def rk4_step(f: Rhs, t: Tensor, x: Tensor, dt: float | Tensor) -> Tensor:
    """Classic RK4 on ``x_dot = f(t, x)`` followed by quaternion renormalization."""
    h = 0.5 * dt
    k1 = f(t, x)
    k2 = f(t + h, x + h * k1)
    k3 = f(t + h, x + h * k2)
    k4 = f(t + dt, x + dt * k3)
    return StateLayout.project(x + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4))
