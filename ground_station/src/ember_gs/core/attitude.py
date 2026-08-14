"""Pure attitude math (numpy only, no Qt) shared by charts and the 3D view."""

from __future__ import annotations

import math

import numpy as np


def quat_to_euler_deg(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """ZYX Euler (roll, pitch, yaw) in degrees from a unit quaternion."""
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    s = 2 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, s)))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return tuple(math.degrees(a) for a in (roll, pitch, yaw))


def quat_to_matrix4(w: float, x: float, y: float, z: float) -> np.ndarray:
    """4x4 homogeneous rotation matrix (column-vector convention) from a
    quaternion. Normalizes first; the zero quaternion maps to identity."""
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(4)
    w, x, y, z = w / n, x / n, y / n, z / n
    m = np.eye(4)
    m[0, 0] = 1 - 2 * (y * y + z * z)
    m[0, 1] = 2 * (x * y - w * z)
    m[0, 2] = 2 * (x * z + w * y)
    m[1, 0] = 2 * (x * y + w * z)
    m[1, 1] = 1 - 2 * (x * x + z * z)
    m[1, 2] = 2 * (y * z - w * x)
    m[2, 0] = 2 * (x * z - w * y)
    m[2, 1] = 2 * (y * z + w * x)
    m[2, 2] = 1 - 2 * (x * x + y * y)
    return m
