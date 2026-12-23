"""Parachutes and streamers.

A deployed device is a drag area trailing from a fixed point of the airframe, so its force
opposes the velocity of *that point* through the air. This is what makes the rocket hang and
swing: tilting moves the force off the centre of mass, and the sideways velocity of the
attachment point damps the swing. No further damping is added.

Inflation. The canopy is full after travelling ``fill_constant`` diameters (Knacke,
*Parachute Recovery Systems Design Manual*, NWC TP 6575, 1991). Until then its drag area
grows with the square of time, the curve that manual gives for solid cloth canopies (Pflanz
method); in other words the open diameter grows linearly. Ludtke (NOLTR 72-146) fits a sixth
power to solid cloth instead, which opens later and harder: for 0.6 to 3 kg rockets under
their main chute the peak load comes out 35 to 80 percent higher. Take the peak as known to
that accuracy only. The descent does not depend on the choice.

Added mass. An accelerating canopy also accelerates the air in and around it, here ``1.068``
times the air inside a hemisphere (Guglieri, *Int. J. Aerospace Eng.* 2012, 182907, for an
impervious canopy; RocketPy uses the same formula). That is 3 to 10 percent of the rocket's
mass under a main chute and lowers the peak load by 2 to 3 percent. The reaction depends on
the acceleration being solved for, so it is evaluated from the forces known here: canopy
drag, thrust and gravity. This leaves out only the drag of the airframe, has no algebraic
loop, and can never exceed the force that causes it. The momentum needed to fill the canopy
is part of the measured growth curve and is not added a second time.

The rocket stays one rigid body: airframe sections hanging apart on a shock cord are not modelled.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

from ..core.constants import G0
from ..core.math3d import cross, safe_norm
from ..core.types import Loads
from ..geometry.model import RecoveryItem
from .interfaces import EpisodeContext, Kinematics, ModuleOutput, PlantModule

ADDED_MASS = 1.068  # accelerated air over the air inside the canopy


class RecoveryModule(PlantModule):
    """Loads of ``M = devices`` recovery devices, opened by events through ``ctx.t_deploy``."""

    def __init__(self, items: Sequence[RecoveryItem]):
        super().__init__()
        self.names = tuple(i.name for i in items)
        self.devices = len(items)
        row = lambda values: torch.tensor([list(values)], dtype=torch.float64)  # noqa: E731
        self.register_buffer("cd_area", row(i.cd_area for i in items))
        self.register_buffer("fill_distance", row(i.fill_constant * i.diameter for i in items))
        self.register_buffer("attachment", torch.tensor([[[0.0, 0.0, i.z_attach] for i in items]], dtype=torch.float64).reshape(1, -1, 3))
        # Cloth keeps its length, so a flat canopy whose radius D/2 becomes the quarter circle
        # of a hemisphere has the inflated radius D / pi.
        self.register_buffer("air_volume", row(2 / 3 * math.pi * (i.diameter / math.pi) ** 3 * (i.kind == "parachute") for i in items))

    def fill_time(self, speed: Tensor) -> Tensor:
        """Inflation time of each device (B, M), s, when opened at airspeed ``speed`` (B, 1).

        Knacke's ``t = n D / v`` diverges for a chute opened near apogee, where the rocket has
        to fall before anything fills. This is the time to cover the same distance ``n D``
        while falling freely, ``v t + g t^2 / 2 = n D``, which tends to ``n D / v`` when fast.
        Ask for it when the device opens, not when it is triggered: the speed changes in between.
        """
        return 2.0 * self.fill_distance / (speed + torch.sqrt(speed**2 + 2.0 * G0 * self.fill_distance))

    def descent_rate(self, mass: Tensor, density: Tensor) -> Tensor:
        """Steady descent speed (B, 1), m/s, with every device open; infinite without devices."""
        return torch.sqrt(2.0 * mass * G0 / (density * self.cd_area.sum(-1, keepdim=True)))

    def contribute(self, k: Kinematics, ctx: EpisodeContext) -> ModuleOutput:
        if self.devices == 0:
            return ModuleOutput()
        opened = ((k.t - ctx.t_deploy) / ctx.fill_time).clamp(0.0, 1.0)     # (B, M) diameter over full diameter
        area = self.cd_area * ctx.ep.chute_cd_scale * opened**2
        rho, mass = k.air.density, k.mass.mass

        arm = self.attachment - k.mass.cg.unsqueeze(1)                      # (B, M, 3) from the CG
        v = k.v_air_b.unsqueeze(1) + cross(k.omega_b.unsqueeze(1), arm)
        drag = (-0.5 * rho * area).unsqueeze(-1) * safe_norm(v) * v

        air = ADDED_MASS * rho * self.air_volume * opened**3                # (B, M) kg
        weight = mass * (k.air.gravity_w.unsqueeze(1) @ k.rot).squeeze(1)   # turned into body axes
        accel = (drag.sum(1) + k.thrust.force_b + weight) / (mass + air.sum(-1, keepdim=True))
        force = drag - air.unsqueeze(-1) * accel.unsqueeze(1)
        return ModuleOutput(Loads(force.sum(1), cross(arm, force).sum(1)), aux={"chute_area": area, "chute_load": safe_norm(force).squeeze(-1)})
