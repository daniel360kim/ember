"""Between the simulator and ``ctrl::Controller`` of the firmware.

=================  ================================  =========================================
                   simulator                         firmware
=================  ================================  =========================================
quaternion         ``(x, y, z, w)``                  ``(w, x, y, z)``
nozzle             ``dx`` turns about body -y, rad   ``x_deg`` turns about body +y, degrees
altitude           of the centre of mass             above where it stood on the pad
=================  ================================  =========================================
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from ..control.base import NavState


def ctrl_fields(nav: NavState, altitude: Tensor) -> Tensor:
    """(B, 12), the fields of ``ctrl::CtrlInput`` in their order."""
    return torch.cat([nav.quat[:, 3:], nav.quat[:, :3], nav.omega, nav.accel, altitude, nav.velocity[:, 2:]], dim=-1)


def ctrl_input(nav: NavState, pad_altitude: float | None = None) -> np.ndarray:
    """The same as the flight computer has them, in single precision.

    ``pad_altitude`` (m) is the altitude the simulator gives a rocket that stands on its pad.
    """
    return np.ascontiguousarray(ctrl_fields(nav, nav.altitude - (pad_altitude or 0.0)).detach().cpu().numpy(), np.float32)


def nozzle_command(gimbal_deg: Tensor, channels: int = 2) -> Tensor:
    """Plant input (B, channels) for ``ctrl::GimbalCmd`` (B, 2) in degrees."""
    x, y = (math.pi / 180.0 * gimbal_deg).split(1, dim=-1)
    return torch.cat([-x, y, gimbal_deg.new_zeros(gimbal_deg.shape[0], channels - 2)], dim=-1)
