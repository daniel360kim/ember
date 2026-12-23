"""A body that moves along given functions of time, as the sensors get to see it.

Rates and accelerations come from numerical derivatives of attitude and position, so nothing here
shares a formula with the code under test.
"""

from __future__ import annotations

import torch

from ember_sim.core.math3d import quat_conj, quat_mul, quat_rotate, quat_rotate_inv
from ember_sim.core.types import AirState, MassState, PlantOutput

F64 = torch.float64
H = 1e-4  # s, step of the numerical derivatives


class RigidMotion:
    """
    Args:
        attitude: (B, 1) times to (B, 4) quaternions.
        position: (B, 1) times to (B, 3) metres, of the centre of mass.
        cg: centre of mass in the body frame, m.
        temperature: of the air on the ground, K.
    """

    def __init__(self, attitude, position=None, cg=(0.0, 0.0, 0.4), g: float = 9.80665, temperature: float = 288.15):
        self.attitude = attitude
        self.position = position or (lambda t: torch.zeros(len(t), 3, dtype=F64))
        self.cg = torch.tensor([cg], dtype=F64)
        self.g = torch.tensor([[0.0, 0.0, -g]], dtype=F64)
        self.temperature = temperature

    def rate(self, t):
        """Body rate from the change of attitude over 2 H."""
        turn = quat_mul(quat_conj(self.attitude(t - H)), self.attitude(t + H))
        return turn[:, :3] * turn[:, 3:].sign() / H

    def acceleration(self, t, point_b=None):
        """World acceleration of the centre of mass, or of a point fixed in the body."""
        def where(t):
            p = self.position(t)
            return p if point_b is None else p + quat_rotate(self.attitude(t), (point_b - self.cg).expand_as(p))
        return (where(t + H) - 2 * where(t) + where(t - H)) / H**2

    def at(self, t) -> tuple[torch.Tensor, PlantOutput]:
        """State and plant output at times ``t`` (B, 1)."""
        b = len(t)
        q, p = self.attitude(t), self.position(t)
        velocity = (self.position(t + H) - self.position(t - H)) / (2 * H)
        x = torch.cat([p, q, velocity, self.rate(t), torch.zeros(b, 4, dtype=F64)], dim=-1)
        one = torch.ones(b, 1, dtype=F64)
        # Air that cools by 6.5 K per kilometre, in hydrostatic balance.
        warm = self.temperature - 0.0065 * p[:, 2:3]
        pressure = 101325.0 * (warm / self.temperature) ** (9.80665 / 287.05287 / 0.0065)
        air = AirState(pressure / (287.05287 * warm), pressure, warm, 340.3 * one, 1.8e-5 * one, torch.zeros(b, 3, dtype=F64), self.g.expand(b, 3))
        mass = MassState(one, self.cg.expand(b, 3), torch.zeros(b, 3, dtype=F64), None, None)
        accel = self.acceleration(t)
        omega_dot = (self.rate(t + H) - self.rate(t - H)) / (2 * H)
        return x, PlantOutput(None, air, mass, None, None, None, accel, omega_dot, quat_rotate_inv(q, accel - self.g))


def tumbling(batch: int = 1, seed: int = 0, size: float = 0.6):
    """Smooth attitudes about three axes, several rad/s at ``size`` 1, different in every row."""
    r = torch.Generator().manual_seed(seed)
    amplitude, frequency, phase = (torch.rand(3, batch, 3, generator=r, dtype=F64) * torch.tensor([1.0, 4.0, 6.28], dtype=F64).reshape(3, 1, 1)).unbind(0)
    axes = torch.eye(3, dtype=F64)

    def attitude(t):
        angles = size * amplitude * torch.sin((1 + frequency) * t + phase)
        q = None
        for k in range(3):
            half = 0.5 * angles[:, k:k + 1]
            turn = torch.cat([axes[k] * half.sin(), half.cos()], dim=-1)
            q = turn if q is None else quat_mul(q, turn)
        return q
    return attitude
