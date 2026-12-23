"""What a flight computer works out while the rocket still stands on the pad."""

from __future__ import annotations

from torch import Tensor

from ..core.math3d import body_axis_w, quat_conj, quat_from_two_vectors, quat_mul

# International barometric formula with the constants of the firmware (bmp388_compensate.cpp). It
# assumes 15 degrees C on the ground. Heights are proportional to the absolute temperature there,
# so on a day 10 K warmer it reads 3 percent low.
_SCALE_HEIGHT = 44330.0     # m
_EXPONENT = 0.1902949


def pressure_altitude(pressure: Tensor, reference: Tensor) -> Tensor:
    """Height (m) above the level where the pressure is ``reference`` (Pa)."""
    return _SCALE_HEIGHT * (1.0 - (pressure / reference) ** _EXPONENT)


def reference_pressure(pressure: Tensor, altitude: Tensor) -> Tensor:
    """The reference for which :func:`pressure_altitude` returns ``altitude``."""
    return pressure / (1.0 - altitude / _SCALE_HEIGHT) ** (1.0 / _EXPONENT)


def level(quat: Tensor, up_b: Tensor) -> Tensor:
    """The attitude nearest to ``quat`` in which the body direction ``up_b`` (B, 3) points up.

    Gravity fixes the tilt and says nothing about the heading, which has to be told: an IMU
    without a magnetometer cannot find north. It is therefore the one thing the filters take from
    the true attitude ``quat``.
    """
    return quat_mul(quat, quat_from_two_vectors(up_b, body_axis_w(quat_conj(quat))))
