"""The sensors of the flight computer: an inertial sensor and a barometer with realistic errors."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..core.math3d import quat_rotate_inv
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import PlantOutput
from ..spec.vehicle import Avionics
from .barometer import PressureSensor
from .base import Measurement, SensorSuite
from .imu import InertialSensor, in_chip_axes


@dataclass
class TickMeasurement(Measurement):
    """Adds what the flight computer has collected from the IMU since the last control tick, and a thermometer."""

    gyro_mean: Tensor       # (B, 3) rad/s, rotation vector turned through since then, over the time it took
    accel_mean: Tensor      # (B, 3) m/s^2
    temperature: Tensor     # (B, 1) K, of the air; the barometer needs one to correct itself


class AvionicsSensors(SensorSuite):
    """IMU and barometer as described by :class:`~ember_sim.spec.vehicle.Avionics`.

    Constant errors (bias, scale, mounting) come from the episode parameters. White noise and bias
    drift are made of the ``noise`` given: without it the sensors are noise-free, but still filtered,
    sampled, limited and rounded.
    """

    def __init__(self, avionics: Avionics, *, dt: float, station: float | None = None):
        """
        Args:
            dt: control tick, s.
            station: height of the IMU in the body frame, m; None keeps it at the centre of mass.
        """
        super().__init__()
        self.imu = InertialSensor(avionics.imu, dt=dt, station=station, offset_xy=avionics.offset_xy)
        self.barometer = PressureSensor(avionics.barometer, dt=dt)
        self.memory_size = self.imu.memory_size + self.barometer.memory_size
        self.draws = self.imu.draws + self.barometer.draws

    def initial_memory(self, out: PlantOutput, x: Tensor, ep: EpisodeParams) -> Tensor:
        return torch.cat([self.imu.initial_memory(out, x, ep), self.barometer.initial_memory(out, x, ep)], dim=-1)

    def at_rest(self, t: Tensor, out: PlantOutput, x: Tensor, ep: EpisodeParams, memory: Tensor) -> TickMeasurement:
        """Weight only, whatever ``out`` says, and the pressure before ``ep.baro_bias`` crept in."""
        weight = quat_rotate_inv(x[:, S.QUAT], -out.air.gravity_w).unsqueeze(1)
        accel = in_chip_axes(ep, weight).squeeze(1) + ep.accel_bias
        return TickMeasurement(ep.gyro_bias, accel, out.air.pressure, torch.ones_like(t), ep.gyro_bias, accel, out.air.temperature)

    def forward(self, t: Tensor, out: PlantOutput, x: Tensor, ep: EpisodeParams, memory: Tensor,
                noise: Tensor | torch.Generator | None = None) -> tuple[TickMeasurement, Tensor]:
        if isinstance(noise, torch.Generator):
            noise = torch.randn(x.shape[0], self.draws, generator=noise, device=x.device, dtype=x.dtype)
        imu_noise, baro_noise = noise.split([self.imu.draws, self.barometer.draws], dim=-1) if noise is not None else (None, None)
        imu_memory, baro_memory = memory.split([self.imu.memory_size, self.barometer.memory_size], dim=-1)
        latest, mean, imu_memory = self.imu(out, x, ep, imu_memory, imu_noise)
        pressure, new, baro_memory = self.barometer(out, ep, baro_memory, baro_noise)
        meas = TickMeasurement(latest[:, :3], latest[:, 3:], pressure, new, mean[:, :3], mean[:, 3:], out.air.temperature)
        return meas, torch.cat([imu_memory, baro_memory], dim=-1)
