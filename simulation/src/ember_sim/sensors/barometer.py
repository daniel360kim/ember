"""Pressure sensor."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..core.math3d import dot
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import PlantOutput
from ..spec.vehicle import Barometer
from .lowpass import LowPass


class PressureSensor(nn.Module):
    """Static pressure behind a low-pass, sampled at a rate of its own.

    The low-pass stands for the digital filter of the chip and for the vent holes of the avionics
    bay. The noise passes it too, so successive samples are as strongly correlated as they are on a
    chip that filters more slowly than it samples. ``Barometer.noise`` is the RMS of a delivered
    sample.

    Left out: the error of the vents themselves. The pressure in the bay is taken as the ambient
    one, whereas air flowing past real holes shifts it by some percent of the dynamic pressure.
    """

    memory_size = 4     # pressure at the last tick, output of the low-pass, last sample, phase of the sample clock
    draws = 1           # random numbers per tick

    def __init__(self, spec: Barometer, *, dt: float):
        """``dt`` is the control tick, s."""
        super().__init__()
        self.dt, self.time_constant, self.rms = dt, spec.time_constant, spec.noise
        self.samples_per_tick = spec.rate * dt
        self.filter = LowPass.over_tick(spec.time_constant, dt)

    def initial_memory(self, out: PlantOutput, x: Tensor, ep: EpisodeParams) -> Tensor:
        """The filter trails the pressure as it does in a steady climb, for starts in mid-flight."""
        trend = out.air.density * dot(out.air.gravity_w, x[:, S.VEL])   # Pa/s
        trailing = out.air.pressure - self.time_constant * trend
        before = self.dt * trend
        return torch.cat([out.air.pressure - before, trailing - before, trailing + ep.baro_bias, torch.zeros_like(trend)], dim=-1)

    def forward(self, out: PlantOutput, ep: EpisodeParams, memory: Tensor, noise: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        """Last sample (Pa), 1 if it is new this tick, and the new memory.

        ``noise`` holds (B, 1) standard normal numbers, or is None for a sensor without noise.
        """
        pressure0, filtered, sample, clock = memory.split(1, dim=-1)
        f = self.filter
        filtered = f.decay * filtered + f.old * pressure0 + f.new * out.air.pressure
        if noise is not None:
            filtered = filtered + f.latest * self.rms * ep.sensor_noise_scale * noise
        clock = clock + self.samples_per_tick
        due = torch.floor(clock + 1e-6)
        new = due.clamp(max=1.0)
        sample = torch.where(new > 0, filtered + ep.baro_bias, sample)
        return sample, new, torch.cat([out.air.pressure, filtered, sample, clock - due], dim=-1)
