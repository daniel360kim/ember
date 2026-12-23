"""Idealised navigation for training and for telling sensor noise from estimation errors."""

from __future__ import annotations

from torch import Tensor

from ..control.base import NavState
from ..core.state import S
from ..sensors.base import Measurement
from .base import Estimator


class NoisyEstimator(Estimator):
    """True attitude, velocity and position, but rates and specific force as the sensors report them."""

    def forward(self, t: Tensor, meas: Measurement, x: Tensor, memory: Tensor) -> tuple[NavState, Tensor]:
        return NavState(t, x[:, S.QUAT], meas.gyro, meas.accel, x[:, 2:3], x[:, S.VEL], x[:, S.POS]), memory
