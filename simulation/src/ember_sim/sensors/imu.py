"""Gyro and accelerometer on one chip."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..core.constants import G0
from ..core.math3d import cross, quat_conj, quat_exp, quat_log, quat_mul, quat_rotate_inv
from ..core.params import EpisodeParams
from ..core.state import S
from ..core.types import PlantOutput
from ..spec.vehicle import Imu
from .lowpass import LowPass

# The in-run gyro bias is a Gauss-Markov process with the RMS of the specification. Its Allan
# deviation has a broad top of 0.62 RMS around 1.9 correlation times, which stands in for the
# flat 0.66 B of a real gyro with bias instability B.
DRIFT_TIME = 100.0  # s, correlation time


def in_chip_axes(ep: EpisodeParams, vectors: Tensor) -> Tensor:
    """Body vectors (B, N, 3) as seen from the axes of a chip mounted with ``ep.imu_misalign``."""
    return quat_rotate_inv(quat_exp(ep.imu_misalign).unsqueeze(1), vectors)


class InertialSensor(nn.Module):
    """Angular rate and specific force where the chip sits, with its errors.

    The true motion is turned into the axes of the chip and passes the low-pass together with the
    white noise. Then come scale error and bias, the limits of the range and the steps of the
    converter.

    The flight computer reads many samples per control tick. A controller gets the last one. An
    attitude filter runs on every one of them, so by the next tick it has integrated their mean,
    which is far less noisy. The true rotation between two ticks is taken from the attitudes, not
    from the rates, so it is exact for any motion in between, coning included.

    Left out: the acceleration of the airframe relative to a centre of mass that moves as
    propellant burns and the motor swings (well under 1 m/s^2), vibration, and the rotation of the
    Earth, which calibration on the pad removes together with the bias.
    """

    memory_size = 19    # attitude at the last tick (4); input and output of the low-pass (6 each); bias drift (3)
    draws = 15          # random numbers per tick: 12 for white noise, 3 for the drift

    def __init__(self, spec: Imu, *, dt: float, station: float | None = None, offset_xy: tuple[float, float] = (0.0, 0.0)):
        """
        Args:
            dt: control tick, s.
            station: height of the chip in the body frame, m; None keeps it level with the centre of mass.
            offset_xy: lateral position, m.
        """
        super().__init__()
        if spec.rate * dt < 1 - 1e-6:
            raise ValueError(f"the IMU delivers {spec.rate:g} samples per second but the control loop runs at {1 / dt:g} Hz; "
                             "raise avionics.imu.rate or lower avionics.control_rate")
        samples = max(1, round(spec.rate * dt))
        self.dt = dt
        self.filter = LowPass.over_tick(1 / (2 * math.pi * spec.bandwidth), dt, samples)
        self.drift_decay = math.exp(-dt / DRIFT_TIME)
        self.drift_kick = spec.gyro_bias_instability * math.sqrt(1 - self.drift_decay**2)

        constant = lambda v: torch.tensor([v], dtype=torch.float64)  # noqa: E731
        full_scale = constant([math.radians(spec.gyro_range_dps)] * 3 + [spec.accel_range_g * G0] * 3)
        step = full_scale / 2 ** (spec.bits - 1)
        # A data sheet gives the density well inside the bandwidth, and that alone decides the mean over a time dt, which is
        # far longer than the filter: density / sqrt(2 dt). The RMS of a sample follows from it.
        rms = constant([spec.gyro_noise_density] * 3 + [spec.accel_noise_density] * 3) / (math.sqrt(2 * dt) * self.filter.mean_rms)
        self.register_buffer("full_scale", full_scale)
        self.register_buffer("step", step)
        self.register_buffer("rms", rms)
        # Rounding errors of single samples are random and average out like noise.
        self.register_buffer("rest_rms", torch.sqrt((self.filter.rest * rms) ** 2 + step**2 / 12 / samples))
        self.register_buffer("position", constant([*offset_xy, station or 0.0]))
        self.register_buffer("from_cg", constant([1.0, 1.0, 0.0 if station is None else 1.0]))    # 0: no arm along the body

    def initial_memory(self, out: PlantOutput, x: Tensor, ep: EpisodeParams) -> Tensor:
        attitude, motion = self._motion(out, x)
        signal = in_chip_axes(ep, motion).flatten(1)
        return torch.cat([attitude, signal, signal, torch.zeros_like(signal[:, :3])], dim=-1)

    def forward(self, out: PlantOutput, x: Tensor, ep: EpisodeParams, memory: Tensor, noise: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        """Latest sample and mean over the tick, each (B, 6) with the rate first, and the new memory.

        ``noise`` holds (B, ``draws``) standard normal numbers, or is None for a sensor without noise.
        """
        attitude0, signal0, filtered0, drift = memory.split([4, 6, 6, 3], dim=-1)
        attitude, motion = self._motion(out, x)
        turn = quat_log(quat_mul(quat_conj(attitude0), attitude)) / self.dt
        turn, rate, force = in_chip_axes(ep, torch.cat([turn.unsqueeze(1), motion], dim=1)).unbind(1)

        f = self.filter
        signal = torch.cat([rate, force], dim=-1)
        filtered = f.decay * filtered0 + f.old * signal0 + f.new * signal
        mean = torch.cat([turn, 0.5 * (signal0[:, 3:] + force)], dim=-1) + f.lead * (signal - signal0)
        if noise is not None:
            white, kick = noise.split([12, 3], dim=-1)
            z1, z2 = (ep.sensor_noise_scale * white).split(6, dim=-1)
            filtered = filtered + f.latest * self.rms * z1
            mean = mean + f.shared * self.rms * z1 + self.rest_rms * z2
            drift = self.drift_decay * drift + self.drift_kick * kick
        mean = mean - f.lag * (filtered - filtered0)

        scale = torch.cat([1.0 + ep.gyro_scale_error, torch.ones_like(force)], dim=-1)
        bias = torch.cat([ep.gyro_bias + drift, ep.accel_bias], dim=-1)
        latest = self._limited(scale * filtered + bias)
        latest = latest + ((latest / self.step).round() * self.step - latest).detach()
        return latest, self._limited(scale * mean + bias), torch.cat([attitude, signal, filtered, drift], dim=-1)

    def _limited(self, reading: Tensor) -> Tensor:
        return torch.minimum(torch.maximum(reading, -self.full_scale), self.full_scale)

    def _motion(self, out: PlantOutput, x: Tensor) -> tuple[Tensor, Tensor]:
        """Attitude (B, 4) of the airframe at the chip, and there (B, 2, 3) rate and specific force."""
        attitude, omega = x[:, S.QUAT], x[:, S.OMEGA]
        arm = self.position - self.from_cg * out.mass.cg
        force = out.specific_force_b + cross(out.omega_dot, arm) + cross(omega, cross(omega, arm))
        if "flex_angle_imu" not in out.aux:
            return attitude, torch.stack([omega, force], dim=1)
        bend = quat_exp(out.aux["flex_angle_imu"])
        motion = torch.stack([omega + out.aux["flex_rate_imu"], force + out.aux["flex_accel_imu"]], dim=1)
        return quat_mul(attitude, bend), quat_rotate_inv(bend.unsqueeze(1), motion)
