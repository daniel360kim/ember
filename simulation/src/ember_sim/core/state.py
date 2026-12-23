"""Integrated state layout.

The first 15 entries are identical to v1. Optional subsystems append named blocks after
``S.BASE``; look those up through :class:`StateLayout` instead of hard-coding indices.
"""

from __future__ import annotations

import torch
from torch import Tensor


class S:
    POS = slice(0, 3)         # vehicle CG in the launch-site ENU frame (z up), m
    QUAT = slice(3, 7)        # body -> world, scalar-last
    VEL = slice(7, 10)        # momentum over mass in the ENU frame, m/s; what this means while a motor burns: dynamics.plant
    OMEGA = slice(10, 13)     # body rates in the body frame, rad/s
    GIMBAL = slice(13, 15)    # actual nozzle deflection (toward body +x, +y), rad
    GIMBAL_RATE = slice(15, 17)
    BASE = 17


class StateLayout:
    """Base state plus optional named blocks, e.g. ``StateLayout(flex=4)``."""

    def __init__(self, **extra: int):
        self.extra: dict[str, slice] = {}
        n = S.BASE
        for name, size in extra.items():
            if size > 0:
                self.extra[name] = slice(n, n + size)
                n += size
        self.dim = n

    def __contains__(self, name: str) -> bool:
        return name in self.extra

    def __getitem__(self, name: str) -> slice:
        return self.extra[name]

    def zeros(self, batch: int, *, device=None, dtype=None) -> Tensor:
        """State at the origin, at rest, nose up."""
        x = torch.zeros(batch, self.dim, device=device, dtype=dtype)
        x[:, 6] = 1.0
        return x

    @staticmethod
    def project(x: Tensor) -> Tensor:
        """Renormalize the attitude quaternion (out of place, differentiable)."""
        q = x[:, S.QUAT]
        return torch.cat([x[:, :3], q / q.norm(dim=-1, keepdim=True), x[:, 7:]], dim=-1)
