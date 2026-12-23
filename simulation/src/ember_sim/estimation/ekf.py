r"""Extended Kalman filter for attitude and gyro bias, with a baro-inertial filter for the climb.

The attitude is a quaternion; the filter estimates its small error (multiplicative or error-state
form). With the error ``e`` in world axes, ``q_true = exp(e) q``, gyro bias error ``b`` and
accelerometer bias error ``a`` in chip axes, the errors obey, for the attitude matrix ``R``::

    e' = -R (b + white noise),   b' = drift,   a' = 0
    R f / g - z = z x e + R a / g + shaking        while the accelerometer reads f = weight only

The accelerometer bias is a state although it cannot be observed apart from the tilt. Without it
the filter would take every reading on the pad for news and end up certain of an attitude that is
as wrong as the accelerometer. Levelling makes the tilt error and that bias two faces of the same
number, and the initial covariance says so.

Under thrust and in free flight an accelerometer says nothing about which way is up. The attitude
is then the integral of the gyro and as good as it was at launch, whatever the filter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn import functional as F

from ..control.base import NavState
from ..core.constants import G0, T_SL
from ..core.math3d import inv3, matvec, quat_exp, quat_mul, quat_normalize, quat_rotate, quat_to_matrix, safe_norm
from ..core.param_defs import PARAM_INDEX
from ..core.state import S
from ..sensors.avionics import TickMeasurement
from ..sensors.imu import DRIFT_TIME
from ..spec.vehicle import Avionics
from .base import Estimator
from .climb import ClimbFilter
from .pad import level, pressure_altitude, reference_pressure

# The accelerometer measures gravity when nothing else pushes: the reading has the size it had on
# the pad, and its direction agrees with the attitude within the uncertainty of both.
GATE = 0.05 * G0            # m/s^2
AGREEMENT = 11.3            # squared error over variance, exceeded by 1 percent of good readings
# A rocket on the pad rocks in the wind and one under a parachute swings.
SHAKING_RMS = 0.2           # m/s^2
SHAKING_TIME = 0.1          # s


def _spread(name: str) -> float:
    """RMS of an episode parameter that is uniform over its usual range."""
    low, high = PARAM_INDEX[name].spread
    return (high - low) / math.sqrt(12)


@dataclass
class EkfState:
    """The memory of the filter, taken apart."""

    quat: Tensor            # (B, 4)
    gyro_bias: Tensor       # (B, 3) rad/s
    accel_bias: Tensor      # (B, 3) m/s^2, including what the mounting error adds on the pad
    covariance: Tensor      # (B, 9, 9) of the errors of attitude (world axes), gyro bias, accelerometer bias
    horizontal: Tensor      # (B, 4) velocity, m/s, and position, m, toward east and north
    climb: Tensor           # (B, 5) state of the climb filter
    gravity: Tensor         # (B, 1) m/s^2, size of the accelerometer reading at rest
    reference: Tensor       # (B, 1) Pa, pressure at altitude zero
    warmth: Tensor          # (B, 1) temperature on the pad over the 288 K of the barometric formula

    SIZES = (4, 3, 3, 81, 4, ClimbFilter.size, 1, 1, 1)

    @classmethod
    def unpack(cls, memory: Tensor) -> "EkfState":
        quat, gyro_bias, accel_bias, covariance, *others = memory.split(cls.SIZES, dim=-1)
        return cls(quat, gyro_bias, accel_bias, covariance.unflatten(1, (9, 9)), *others)

    def pack(self) -> Tensor:
        return torch.cat([getattr(self, name).flatten(1) for name in self.__dataclass_fields__], dim=-1)


class EkfEstimator(Estimator):
    """Attitude, gyro bias, altitude and climb rate.

    The pressure altitude is corrected for the temperature on the pad, which the firmware ignores.
    A sun-baked avionics bay, 10 K above the air outside, would still make it 3 percent wrong.

    Horizontal velocity and position are dead reckoning from the accelerometer. They help to hold
    the rocket over the pad for the few seconds of a burn, but nothing corrects them: a tilt error
    of one degree under 2 g adds 0.35 m/s every second.

    The noise model comes from the specification of the sensors, the initial uncertainty from the
    usual ranges of ``gyro_bias``, ``accel_bias`` and ``imu_misalign``. Scale errors of the gyro
    are not in it; they matter when the rocket rolls by whole turns.
    """

    memory_size = sum(EkfState.SIZES)

    def __init__(self, avionics: Avionics, *, dt: float, steps: int = 1):
        super().__init__()
        self.dt, self.steps, self.step = dt, steps, dt / steps
        imu = avionics.imu
        self.climb = ClimbFilter(avionics.barometer, imu, dt=dt)
        self.shaking = 2 * SHAKING_TIME / self.step * (SHAKING_RMS / G0) ** 2   # variance of white noise that does as much

        blocks = lambda *v: torch.tensor(v, dtype=torch.float64).repeat_interleave(3).diag().unsqueeze(0)  # noqa: E731
        drift = 2 * imu.gyro_bias_instability**2 / DRIFT_TIME
        accel_bias = _spread("accel_bias") ** 2 + (G0 * _spread("imu_misalign")) ** 2
        self.register_buffer("process", self.step * blocks(imu.gyro_noise_density**2 / 2, drift, 0.0))
        self.register_buffer("prior", blocks(0.0, _spread("gyro_bias") ** 2, accel_bias))
        self.register_buffer("eye", torch.eye(9, dtype=torch.float64).unsqueeze(0))
        self.register_buffer("up_w", torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64))
        self.register_buffer("up_cross", torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float64))

    def initial_memory(self, meas: TickMeasurement, x: Tensor) -> Tensor:
        """Level by the accelerometer. Heading, position and velocity come from the true state."""
        gravity = safe_norm(meas.accel)
        quat = level(x[:, S.QUAT], meas.accel / gravity)
        # Levelling has turned the accelerometer bias into a tilt error, e = z x (R a) / g.
        couple = self.eye + F.pad(self.up_cross @ quat_to_matrix(quat) / G0, (6, 0, 0, 6))
        altitude, unbiased, warmth = x[:, 2:3], torch.zeros_like(meas.gyro), meas.temperature / T_SL
        return EkfState(
            quat=quat, gyro_bias=unbiased, accel_bias=unbiased, covariance=couple @ self.prior @ couple.transpose(1, 2),
            horizontal=torch.cat([x[:, 7:9], x[:, 0:2]], dim=-1), climb=self.climb.start(altitude, x[:, 9:10]),
            gravity=gravity, reference=reference_pressure(meas.pressure, altitude / warmth), warmth=warmth,
        ).pack()

    def forward(self, t: Tensor, meas: TickMeasurement, x: Tensor, memory: Tensor) -> tuple[NavState, Tensor]:
        s = EkfState.unpack(memory)
        for _ in range(self.steps):
            s, rot = self._turn(s, meas.gyro_mean)
            s = self._level(s, rot, meas.accel_mean)
        s = self._move(s, meas)
        velocity, position = s.horizontal.split(2, dim=-1)
        altitude, climb = s.climb[:, :1], s.climb[:, 1:2]
        nav = NavState(
            time=t, quat=s.quat, omega=meas.gyro - s.gyro_bias, accel=meas.accel, altitude=altitude,
            velocity=torch.cat([velocity, climb], dim=-1), position=torch.cat([position, altitude], dim=-1),
        )
        return nav, s.pack()

    def _turn(self, s: EkfState, gyro: Tensor) -> tuple[EkfState, Tensor]:
        """Integrate the gyro over one step. Also returns the new attitude as a matrix."""
        quat = quat_mul(s.quat, quat_exp(self.step * (gyro - s.gyro_bias)))
        rot = quat_to_matrix(quat)
        transition = self.eye + F.pad(-self.step * rot, (3, 3, 0, 6))
        return replace(s, quat=quat, covariance=transition @ s.covariance @ transition.transpose(1, 2) + self.process), rot

    def _level(self, s: EkfState, rot: Tensor, accel: Tensor) -> EkfState:
        """Compare the accelerometer with gravity, if gravity is what it measures."""
        per_accel = rot / G0
        h = F.pad(self.up_cross, (0, 6)) + F.pad(per_accel, (6, 0))
        off = matvec(per_accel, accel - s.accel_bias) - s.gravity / G0 * self.up_w
        shared = s.covariance @ h.transpose(1, 2)
        weight = inv3(h @ shared + self.shaking * self.eye[:, :3, :3])
        same_size = (safe_norm(accel) - s.gravity).abs() < GATE
        same_direction = (off * matvec(weight, off)).sum(-1, keepdim=True) < AGREEMENT
        gain = shared @ weight * (same_size & same_direction).to(accel.dtype).unsqueeze(-1)
        tilt, gyro, acc = matvec(gain, off).split(3, dim=-1)
        return replace(
            s, quat=quat_normalize(quat_mul(quat_exp(tilt), s.quat)), gyro_bias=s.gyro_bias + gyro, accel_bias=s.accel_bias + acc,
            covariance=s.covariance - gain @ shared.transpose(1, 2),
        )

    def _move(self, s: EkfState, meas: TickMeasurement) -> EkfState:
        """Integrate the accelerometer over the tick and take in the barometer."""
        acceleration = quat_rotate(s.quat, meas.accel_mean - s.accel_bias) - s.gravity * self.up_w
        velocity, position = s.horizontal.split(2, dim=-1)
        faster = velocity + self.dt * acceleration[:, :2]
        position = position + 0.5 * self.dt * (velocity + faster)
        climb = self.climb(s.climb, acceleration[:, 2:], s.warmth * pressure_altitude(meas.pressure, s.reference), meas.pressure_new)
        return replace(s, horizontal=torch.cat([faster, position], dim=-1), climb=climb)
