"""Attitude references."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .base import NavState, Reference


class Guidance(nn.Module):
    """``ref = guidance(nav, launch_quat)``; stateless so it can be evaluated anywhere."""

    def forward(self, nav: NavState, launch_quat: Tensor) -> Reference:
        raise NotImplementedError


class HoldVertical(Guidance):
    """Nose up, keeping the current heading free: only tilt is an error."""

    def forward(self, nav: NavState, launch_quat: Tensor) -> Reference:
        # Vertical attitude with the same twist about the body axis: swing-twist decomposition.
        z, w = nav.quat[:, 2:3], nav.quat[:, 3:4]
        n = torch.sqrt(z * z + w * w).clamp_min(1e-6)
        zero = torch.zeros_like(z)
        return Reference(torch.cat([zero, zero, z / n, w / n], dim=-1), torch.zeros_like(nav.omega))
