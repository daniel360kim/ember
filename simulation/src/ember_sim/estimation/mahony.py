"""The navigation that runs on the flight computer today.

Attitude is ``MahonyFilter`` (firmware/flight_computer/src/control/attitude_filter.cpp) as the
firmware configures it, altitude and climb rate are the lines after "Baro at 50 Hz" in main.cpp.
tests/estimation/test_mahony.py compiles the C++ and compares step by step.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..control.base import NavState
from ..core.constants import G0
from ..core.math3d import cross, quat_deriv, quat_normalize, quat_rotate_inv, safe_norm
from ..core.state import S
from ..sensors.avionics import TickMeasurement
from ..sensors.base import Measurement
from .base import Estimator
from .pad import level, pressure_altitude, reference_pressure

KP = 1.0                    # rad/s of correction per radian between measured and estimated vertical
GATE = (0.9, 1.1)           # g, the accelerometer is believed when its magnitude lies in between
CLIMB_SMOOTHING = 0.25      # weight of the newest barometric climb rate
SAMPLE_GAP = (1e-3, 1.0)    # s between barometer samples that give a climb rate
NO_SAMPLE_YET = 1e9         # s


def mahony_step(quat: Tensor, gyro: Tensor, accel: Tensor, up_w: Tensor, dt: float) -> Tensor:
    """One ``MahonyFilter::Update``. ``up_w`` is the world z axis, (1, 3) or (B, 3).

    The integral of the C++ filter is left out, because the firmware sets its gain to zero.
    """
    magnitude = safe_norm(accel)
    gated = ((magnitude > GATE[0] * G0) & (magnitude < GATE[1] * G0)).to(accel.dtype)
    error = cross(accel / magnitude, quat_rotate_inv(quat, up_w.expand_as(accel)))
    return quat_normalize(quat + dt * quat_deriv(quat, gyro + KP * gated * error))


class MahonyEstimator(Estimator):
    """Complementary filter for the attitude, differentiated pressure altitude for the climb rate.

    The firmware runs the filter on every IMU sample. Here it runs ``steps`` times per control
    tick on the means over the tick, which comes to the same thing at the rates of a rocket.

    Altitude counts from the launch site, as in the simulator. The firmware counts from where the
    barometer stood, a constant less. Horizontal velocity and position are not estimated and read
    zero. ``omega`` is the gyro as it comes, because main.cpp hands the controller the raw rate and
    not the one the filter has corrected. On the real board that includes the whole zero-rate
    offset of the chip, up to about one degree per second; here only what calibration leaves of it.
    """

    memory_size = 8     # attitude (4), altitude, climb rate, reference pressure, time since the last barometer sample

    def __init__(self, *, dt: float, steps: int = 1):
        super().__init__()
        self.dt, self.steps = dt, steps
        self.register_buffer("up_w", torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64))

    def initial_memory(self, meas: Measurement, x: Tensor) -> Tensor:
        """The state the filter settles in on the pad: level, but for a tilt that balances the gyro bias.

        The heading, and for starts in mid-flight altitude and climb rate, come from the true state.
        """
        up = meas.accel / safe_norm(meas.accel)
        up = up - cross(meas.gyro, up) / KP
        altitude, climb = x[:, 2:3], x[:, 9:10]
        reference = reference_pressure(meas.pressure, altitude)
        return torch.cat([level(x[:, S.QUAT], up), altitude, climb, reference, torch.full_like(altitude, NO_SAMPLE_YET)], dim=-1)

    def forward(self, t: Tensor, meas: TickMeasurement, x: Tensor, memory: Tensor) -> tuple[NavState, Tensor]:
        quat, altitude, climb, reference, age = memory.split([4, 1, 1, 1, 1], dim=-1)
        for _ in range(self.steps):
            quat = mahony_step(quat, meas.gyro_mean, meas.accel_mean, self.up_w, self.dt / self.steps)

        age = age + self.dt
        new = meas.pressure_new > 0
        latest = torch.where(new, pressure_altitude(meas.pressure, reference), altitude)
        usable = new & (age > SAMPLE_GAP[0]) & (age < SAMPLE_GAP[1])
        slope = (latest - altitude) / age
        climb = torch.where(usable, climb + CLIMB_SMOOTHING * (slope - climb), climb)
        age = torch.where(new, torch.zeros_like(age), age)

        unknown = torch.zeros_like(memory[:, :2])
        velocity, position = torch.cat([unknown, climb], dim=-1), torch.cat([unknown, latest], dim=-1)
        nav = NavState(t, quat, meas.gyro, meas.accel, latest, velocity, position)
        return nav, torch.cat([quat, latest, climb, reference, age], dim=-1)
