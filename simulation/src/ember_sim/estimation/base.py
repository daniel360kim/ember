"""Turning measurements into the state the controller acts on."""

from __future__ import annotations

from torch import Tensor, nn

from ..control.base import NavState
from ..core.state import S
from ..sensors.base import Measurement


class Estimator(nn.Module):
    """``nav, memory = estimator(t, meas, x, memory)``.

    ``x`` is the true state. Only :class:`TruthEstimator` and the deliberately idealised
    modes may read it; real filters must work from ``meas`` alone.
    """

    dt: float = 0.01
    memory_size: int = 0

    def initial_memory(self, meas: Measurement, x: Tensor) -> Tensor:
        """Pad alignment: called once before launch with the vehicle at rest."""
        return x.new_zeros(x.shape[0], self.memory_size)

    def forward(self, t: Tensor, meas: Measurement, x: Tensor, memory: Tensor) -> tuple[NavState, Tensor]:
        raise NotImplementedError


class TruthEstimator(Estimator):
    """The controller sees the exact state."""

    def forward(self, t, meas, x, memory):
        return NavState(t, x[:, S.QUAT], x[:, S.OMEGA], meas.accel, x[:, 2:3], x[:, S.VEL], x[:, S.POS]), memory
