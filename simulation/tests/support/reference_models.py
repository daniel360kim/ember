"""Minimal models with closed-form behaviour, for testing the plant in isolation."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ember_sim.core.types import AirState, PropulsionState
from ember_sim.geometry.model import MassItem


class UniformEnvironment(nn.Module):
    """Constant gravity and constant air."""

    def __init__(self, g: float = 0.0, rho: float = 0.0, wind=(0.0, 0.0, 0.0), earth_rate=(0.0, 0.0, 0.0)):
        super().__init__()
        t = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
        self.register_buffer("g", t([[0.0, 0.0, -g]]))
        self.register_buffer("wind", t([list(wind)]))
        self.register_buffer("earth_rate_w", t(list(earth_rate)))
        self.rho = rho

    def sample(self, t, pos_w, ep):
        one = torch.ones_like(pos_w[:, :1])
        return AirState(one * self.rho, one * 101325.0 * (self.rho > 0), one * 288.15, one * 340.3, one * 1.8e-5,
                        self.wind.expand_as(pos_w), self.g.expand_as(pos_w))


class CylinderMotor(nn.Module):
    """Constant thrust and mass flow; a solid cylinder of propellant burning from its aft face."""

    def __init__(self, thrust=20.0, ve=1500.0, prop_mass=0.5, prop_len=0.3, radius=0.02, case_mass=0.1, aft=(0.0, 0.0, 0.0),
                 exit_radius=0.01, gimbaled=False, count=1):
        super().__init__()
        t = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)  # noqa: E731
        k = count
        self.count, self.f, self.m_p, self.len, self.rad = k, thrust, prop_mass, prop_len, radius
        self.flow = thrust / ve
        self.register_buffer("aft_b", t([aft] * k))
        self.register_buffer("axis_b", t([[0, 0, 1.0]] * k))
        self.register_buffer("exit_radius", t([exit_radius] * k))
        self.register_buffer("case_mass", t([case_mass] * k))
        self.register_buffer("case_cg", t([prop_len / 2] * k))
        self.register_buffer("case_inertia", t([[case_mass * prop_len**2 / 12, case_mass * radius**2]] * k))
        self.register_buffer("gimbaled", t([1.0 if gimbaled else 0.0] * k))
        self.register_buffer("burn_time", t([prop_mass / self.flow if self.flow > 0 else 0.0] * k))

    def sample(self, t, t_ignite, pressure, ep):
        tm = t - t_ignite
        on = ((tm >= 0) & (tm < self.burn_time)).to(t.dtype)
        used = (tm.clamp_min(0.0).minimum(self.burn_time.expand_as(tm))) * self.flow
        m = self.m_p - used
        length = self.len * m / self.m_p            # remaining cylinder, forward end fixed
        l_rate = -self.len * self.flow / self.m_p * on
        mdot = self.flow * on
        ia = 0.5 * m * self.rad**2
        it = m * (3 * self.rad**2 + length**2) / 12
        ia_d = -0.5 * mdot * self.rad**2
        it_d = -mdot * (3 * self.rad**2 + length**2) / 12 + m * 2 * length * l_rate / 12
        return PropulsionState(self.f * on, mdot, m, self.len - length / 2, -l_rate / 2,
                               torch.stack([it, ia], -1), torch.stack([it_d, ia_d], -1), on)


def rod_airframe(mass=1.0, length=1.0, radius=0.04, cg_z=0.6) -> MassItem:
    it = mass * (3 * radius**2 + length**2) / 12
    return MassItem("airframe", mass, np.array([0.0, 0.0, cg_z]), np.diag([it, it, mass * radius**2]))
