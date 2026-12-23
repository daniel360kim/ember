"""Altitude and climb rate from the accelerometer and the barometer together."""

from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import expm, solve_discrete_are
from torch import Tensor, nn

from ..core.constants import P_SL
from ..spec.vehicle import Barometer, Imu
from .pad import pressure_altitude

# What the accelerometer gets wrong along the vertical once its reading at rest has been taken out:
# scale error and tilt error, which come and go with the thrust.
OFFSET_RMS = 0.2            # m/s^2, one percent of a 2 g boost
OFFSET_TIME = 2.0           # s


class ClimbFilter(nn.Module):
    """Steady-state Kalman filter for the vertical motion.

    States are altitude, climb rate, the offset of the measured acceleration, and the altitude as
    it leaves the low-pass of the barometer. The last one is why the estimate does not trail: at
    50 m/s a time constant of 50 ms alone would cost 2.5 m. The noise of the barometer passes the
    same low-pass, so it drives that state as well.

    The gain is constant. Sample times and noise do not change in flight, and altitude and climb
    rate are known at launch, so there is no transient worth a covariance matrix in the memory.
    Only the first sample is treated differently: it sets the altitude, because what the barometer
    has drifted since its reference was taken on the pad must not look like a climb.

    Attributes:
        covariance: (4, 4) of the estimation error just after a barometer sample, SI.
    """

    size = 5    # the four states, and 1 until the first sample has arrived

    def __init__(self, barometer: Barometer, imu: Imu, *, dt: float):
        """``dt`` is the control tick, s."""
        super().__init__()
        self.lag = max(barometer.time_constant, 0.1 * dt)       # s, below that it makes no difference
        noise = barometer.noise * _metres_per_pascal()
        a = np.zeros((4, 4))
        a[0, 1] = a[1, 2] = 1.0
        a[3, 0], a[3, 3] = 1 / self.lag, -1 / self.lag
        density = np.diag([0.0, imu.accel_noise_density**2 / 2, 2 * OFFSET_RMS**2 / OFFSET_TIME, 2 * noise**2 / self.lag])
        transition, push, process = discretise(a, np.array([[0.0], [1.0], [0.0], [0.0]]), density, dt)

        ticks = max(1, round(1 / (barometer.rate * dt)))        # between two samples
        over, added = np.eye(4), np.zeros((4, 4))
        for _ in range(ticks):
            over, added = transition @ over, transition @ added @ transition.T + process
        see = np.array([[0.0, 0.0, 0.0, 1.0]])
        # The sample itself is exact but for rounding in the converter, far below its noise.
        rounding = np.array([[(0.1 * noise) ** 2 + 1e-8]])
        before = solve_discrete_are(over.T, see.T, added, rounding)
        gain = before @ see.T / (see @ before @ see.T + rounding)
        self.covariance = before - gain @ see @ before
        first = np.array([[1.0], [0.0], [0.0], [1.0]])          # gain for the first sample; "extra" is what it has beyond the others
        for name, value in (("transition", transition.T), ("push", push.T), ("gain", gain.T), ("extra", (first - gain).T)):
            self.register_buffer(name, torch.as_tensor(value.copy(), dtype=torch.float64))

    def start(self, altitude: Tensor, climb: Tensor) -> Tensor:
        """State (B, 5) with known altitude (m) and climb rate (m/s)."""
        return torch.cat([altitude, climb, torch.zeros_like(climb), altitude - self.lag * climb, torch.ones_like(climb)], dim=-1)

    def forward(self, state: Tensor, acceleration: Tensor, altitude: Tensor, new: Tensor) -> Tensor:
        """State one tick later.

        Args:
            acceleration: (B, 1) m/s^2 upward, mean over the tick.
            altitude: (B, 1) m, last barometer sample.
            new: (B, 1) 1 if that sample arrived in this tick, else 0.
        """
        state, waiting = state[:, :4], state[:, 4:]
        state = state @ self.transition + acceleration * self.push
        state = state + new * (altitude - state[:, 3:]) * (self.gain + waiting * self.extra)
        return torch.cat([state, waiting * (1.0 - new)], dim=-1)


def discretise(a: np.ndarray, b: np.ndarray, density: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transition, input matrix and noise covariance of ``x' = a x + b u + noise`` over one step (Van Loan)."""
    n, m = b.shape
    held = expm(np.block([[a, b], [np.zeros((m, n + m))]]) * dt)
    noisy = expm(np.block([[-a, density], [np.zeros((n, n)), a.T]]) * dt)
    transition = held[:n, :n]
    return transition, held[:n, n:], transition @ noisy[:n, n:]


def _metres_per_pascal() -> float:
    """Slope of the barometric formula at sea level."""
    return float(pressure_altitude(P_SL - 1.0, P_SL))
