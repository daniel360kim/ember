"""Roll-control reaction wheel."""

from __future__ import annotations

import torch

from ..spec.vehicle import ReactionWheel
from .interfaces import EpisodeContext, Kinematics, ModuleOutput, PlantModule


class ReactionWheelModule(PlantModule):
    """A wheel on the body z axis that trades momentum with the airframe.

    ``u["wheel"]`` is the torque wanted *on the rocket* about +z, N m. The state is the
    momentum stored in the wheel relative to the airframe (N m s) and the motor torque
    (N m), which follows the command with a first-order lag. Positive torque on the rocket
    therefore drives the stored momentum negative.

    Near full speed the motor can only deliver the torque that would bring the wheel to
    ``max_momentum`` within one time constant, and none once it is there. Limiting the rate
    this way keeps the right-hand side continuous. Whatever is delivered enters the plant as
    ``h_rel`` and its exact derivative, so total angular momentum is conserved, gyroscopic
    coupling included.
    """

    states = {"wheel": 2}
    controls = {"wheel": 1}

    def __init__(self, spec: ReactionWheel):
        super().__init__()
        self.max_torque, self.max_momentum, self.time_constant = spec.max_torque, spec.max_momentum, spec.time_constant

    def contribute(self, k: Kinematics, ctx: EpisodeContext) -> ModuleOutput:
        momentum, torque = self._state(k, "wheel").split(1, dim=-1)
        command = self._command(k, "wheel").clamp(-self.max_torque, self.max_torque)
        room_up = (self.max_momentum - momentum) / self.time_constant
        room_down = (-self.max_momentum - momentum) / self.time_constant
        momentum_rate = torch.minimum(torch.maximum(-torque, room_down), room_up)
        torque_rate = (command - torque) / self.time_constant
        zero = torch.zeros_like(momentum)
        return ModuleOutput(
            xdot={"wheel": torch.cat([momentum_rate, torque_rate], dim=-1)},
            h_rel=torch.cat([zero, zero, momentum], dim=-1),
            h_rel_dot=torch.cat([zero, zero, momentum_rate], dim=-1),
            aux={"wheel_torque": -momentum_rate},
        )
