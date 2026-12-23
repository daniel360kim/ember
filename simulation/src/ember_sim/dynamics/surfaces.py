"""Servo-driven aerodynamic surfaces: control fins and airbrakes.

The modules here integrate where the surfaces *are*; the plant hands those states to the
aerodynamic model, which turns them into forces.

Sign of a fin deflection. Fin ``i`` of a set sits at roll angle ``theta_i = rotation + 2 pi i /
count`` from body +x toward +y. A positive deflection turns its leading edge toward
increasing ``theta``, so in forward flight the fin is pushed that way and every positively
deflected fin rolls the rocket about +z, like a positive ``FinGeometry.cant``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

from ..geometry.model import FinGeometry
from ..spec.vehicle import Airbrakes
from .interfaces import EpisodeContext, Kinematics, ModuleOutput, PlantModule


class ControlFinModule(PlantModule):
    """Fin servos: first-order lag with a slew limit and a travel limit, one per fin.

    ``u["fins"]`` and ``x["fins"]`` hold deflections in radians, the sets in the order given
    and the fins of a set by increasing roll angle. Use :meth:`mixer` to command body axes.
    """

    def __init__(self, fins: Sequence[FinGeometry]):
        super().__init__()
        fixed = [f.name for f in fins if f.control is None]
        if fixed or not fins:
            raise ValueError(f"steerable fins need a 'control' entry in their fin set; {', '.join(fixed) or 'no fin set'} has none")
        servos = [f.control for f in fins for _ in range(f.count)]
        row = lambda values: torch.tensor([list(values)], dtype=torch.float64)  # noqa: E731
        self.register_buffer("limit", row(math.radians(c.limit_deg) for c in servos))
        self.register_buffer("rate_limit", row(math.radians(c.rate_limit_deg_s) for c in servos))
        self.register_buffer("time_constant", row(c.time_constant for c in servos))
        self.fins = tuple(fins)
        self.states = {"fins": len(servos)}
        self.controls = {"fins": len(servos)}

    def mixer(self, cg_station: float) -> Tensor:
        """(N, 3) matrix ``m`` such that ``command @ m.T`` deflects the fins to turn the rocket.

        ``command`` (B, 3) is (roll, pitch, yaw) in radians of fin deflection, positive for a
        positive torque about body +z, +x and +y. A pitch command deflects a fin at roll angle
        ``theta`` by ``cos(theta)`` of it and a yaw command by ``sin(theta)``, reversed for fins
        ahead of the centre of gravity at ``cg_station``. With three or more evenly spaced fins
        the axes do not disturb each other and no smaller deflections give the same torque.
        With one or two fins the axes are coupled or missing, as the hardware dictates.
        """
        rows = []
        for f in self.fins:
            side = 1.0 if f.z_root_le - float(f.outline[:, 0].mean()) < cg_station else -1.0
            roll, tilt = f.control.axes != "pitch_yaw", side * (f.control.axes != "roll")
            for i in range(f.count):
                theta = f.rotation + 2.0 * math.pi * i / f.count
                rows.append([float(roll), tilt * math.cos(theta), tilt * math.sin(theta)])
        return self.limit.new_tensor(rows)

    def contribute(self, k: Kinematics, ctx: EpisodeContext) -> ModuleOutput:
        target = torch.clamp(self._command(k, "fins"), -self.limit, self.limit)
        rate = (target - self._state(k, "fins")) / self.time_constant
        return ModuleOutput(xdot={"fins": torch.clamp(rate, -self.rate_limit, self.rate_limit)})


class AirbrakeModule(PlantModule):
    """Airbrake deployment from 0 (flush) to 1 (fully out), following its command with a first-order lag."""

    states = {"airbrake": 1}
    controls = {"airbrake": 1}

    def __init__(self, spec: Airbrakes):
        super().__init__()
        self.time_constant = spec.time_constant

    def contribute(self, k: Kinematics, ctx: EpisodeContext) -> ModuleOutput:
        target = self._command(k, "airbrake").clamp(0.0, 1.0)
        return ModuleOutput(xdot={"airbrake": (target - self._state(k, "airbrake")) / self.time_constant})
