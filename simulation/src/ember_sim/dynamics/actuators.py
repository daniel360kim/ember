"""Gimbal servo dynamics."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..core.params import EpisodeParams
from ..spec.vehicle import Gimbal


class GimbalServo(nn.Module):
    """Position servo per axis: position loop, rate limit, rate loop.

    In its linear range the second-order model is exactly
    ``d'' = wn^2 (cmd - d) - 2 zeta wn d'``; limiting the *rate reference* rather than the
    state keeps the right-hand side Lipschitz, so adaptive steps and gradients behave.
    Free play, quantization and transport delay act on the command stream between control
    ticks and live in the closed loop (``sim``), not here.

    The first-order model is v1's. Its speed jumps with the command, which would take an infinite
    torque, so the airframe's reaction to the accelerating motor is left out with it.
    """

    def __init__(self, spec: Gimbal):
        super().__init__()
        self.spec = spec
        self.limit = math.radians(spec.limit_deg)
        self.rate_limit = math.radians(spec.rate_limit_deg_s) if spec.rate_limit_deg_s else float("inf")
        self.accel_limit = math.radians(spec.accel_limit_deg_s2) if spec.accel_limit_deg_s2 else float("inf")
        self.first_order = spec.model == "first_order"
        self.register_buffer("zero", torch.tensor([[math.radians(a) for a in spec.zero_deg]], dtype=torch.float64))
        self.register_buffer("travel", torch.tensor([spec.travel], dtype=torch.float64))

    def gain(self, ep: EpisodeParams) -> Tensor:
        """(B, 2) how far the nozzle turns for each radian that the servos do."""
        return self.travel * ep.gimbal_gain

    def nozzle(self, angle: Tensor, ep: EpisodeParams) -> Tensor:
        """(B, 2) where the linkage puts the nozzle, rad, with the servos at ``angle``."""
        return angle * self.gain(ep) + self.zero + ep.gimbal_bias

    def rates(self, angle: Tensor, rate: Tensor, command: Tensor, ep: EpisodeParams) -> tuple[Tensor, Tensor]:
        """Time derivatives of (deflection, deflection rate)."""
        cmd = command.clamp(-self.limit, self.limit)
        tau = self.spec.time_constant * ep.gimbal_tau_scale
        r_max = self.rate_limit * ep.gimbal_rate_scale
        if self.first_order:
            want = (cmd - angle) / tau
            return want.clamp(-r_max, r_max), rate * 0.0
        zeta = self.spec.damping_ratio
        want = ((cmd - angle) / (2.0 * zeta * tau)).clamp(-r_max, r_max)
        acc = (2.0 * zeta / tau) * (want - rate)
        if math.isfinite(self.accel_limit):
            acc = acc.clamp(-self.accel_limit, self.accel_limit)
        return rate, acc
