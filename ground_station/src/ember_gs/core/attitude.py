"""What a quaternion means for a rocket that stands on its tail. For numbers and for arrays."""

from __future__ import annotations

import numpy as np


def lean_of(x, y, z, w):
    """Tilt from the vertical and where the nose leans to, in body axes; all in deg.

    The quaternion turns body into world and may be anything but zero. The vertical, seen in body axes, is the last
    row of its matrix; the nose leans to the side that the vertical points away from.
    """
    up_x, up_y, up_z = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    side = np.hypot(up_x, up_y)
    tilt = np.degrees(np.arctan2(side, up_z))
    scale = np.where(side > 1e-9, tilt / np.maximum(side, 1e-9), 0.0)
    return tilt, -up_x * scale, -up_y * scale


def spin_of(z, w):
    """Turn about the long axis, deg, between -180 and 180. Relative: the board has no compass."""
    angle = 2 * np.degrees(np.arctan2(z, w))
    return (angle + 180) % 360 - 180


def scalar(q_xyz: tuple[int, int, int], scale: float) -> tuple[float, float, float, float]:
    """The quaternion that a frame holds without its last component, which is never negative."""
    x, y, z = (v / scale for v in q_xyz)
    return x, y, z, max(0.0, 1.0 - x * x - y * y - z * z) ** 0.5
