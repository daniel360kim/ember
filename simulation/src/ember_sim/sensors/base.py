"""What the flight computer's sensors deliver each control tick."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..core.params import EpisodeParams
from ..core.types import PlantOutput


@dataclass
class Measurement:
    gyro: Tensor            # (B, 3) rad/s, body axes as the firmware reports them
    accel: Tensor           # (B, 3) m/s^2 specific force
    pressure: Tensor        # (B, 1) Pa
    pressure_new: Tensor    # (B, 1) 1 when this tick carries a fresh barometer sample


class SensorSuite(nn.Module):
    """``meas, memory = sensors(t, out, x, ep, memory, noise)``.

    ``memory`` is one ``(B, n)`` tensor (filters, bias drift, sample clocks). ``noise`` holds (B, ``draws``)
    standard normal numbers, or is a generator to draw them from. It is the only source of randomness;
    None stands for sensors without noise.
    """

    memory_size: int = 0
    draws: int = 0          # random numbers per row and tick

    def initial_memory(self, out: PlantOutput, x: Tensor, ep: EpisodeParams) -> Tensor:
        return x.new_zeros(x.shape[0], self.memory_size)

    def at_rest(self, t: Tensor, out: PlantOutput, x: Tensor, ep: EpisodeParams, memory: Tensor) -> Measurement:
        """Mean reading while the vehicle stood still in the attitude of ``x`` before launch; estimators align with it."""
        return self(t, out, x, ep, memory)[0]

    def forward(self, t: Tensor, out: PlantOutput, x: Tensor, ep: EpisodeParams, memory: Tensor,
                noise: Tensor | torch.Generator | None = None) -> tuple[Measurement, Tensor]:
        raise NotImplementedError


class IdealSensors(SensorSuite):
    """No noise, no lag, IMU at the centre of mass."""

    def forward(self, t, out, x, ep, memory, noise=None):
        return Measurement(x[:, 10:13], out.specific_force_b, out.air.pressure, torch.ones_like(t)), memory
