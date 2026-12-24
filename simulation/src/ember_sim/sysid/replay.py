"""Flying the recorded attitude again, for rockets that are steered.

A rocket without fins cannot be simulated from its recorded nozzle commands alone. The least
difference between model and rocket grows until it tumbles, within a second for Atlas. So the
simulated rocket gets the recorded commands plus whatever it takes to follow the recorded attitude:
a regulator closes the loop on the difference. The commands that this needs are compared with the
recorded ones. With the right parameters the two agree; a nozzle that is mounted half a degree
askew shows as a command that is off by half a degree.

What counts is the direction of gravity as seen from the rocket. That way neither the unknown heading of
the flight computer nor a roll that the simulation does not share matters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ..control.base import Controller, NavState, Reference
from ..control.factory import build_controller
from ..core.constants import G0
from ..core.interp import Table1D
from ..core.math3d import quat_from_two_vectors, quat_mul, quat_rotate_inv
from ..dynamics.interfaces import NEVER
from ..spec.control import LqrSpec
from .flightlog import FlightLog, thin

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

#: What a log has to hold.
NEEDED = ("quaternion.x", "quaternion.y", "quaternion.z", "quaternion.w", "omega.x", "omega.y", "gimbal_command.x", "gimbal_command.y")

_MOVING = 0.02          # m/s, climb rate that means the rocket has left the pad


class FollowRecord(Controller):
    """Recorded commands plus those of a regulator that keeps the simulated rocket at the recorded attitude.

    Record and simulation run on one clock from the liftoff on, which the controller notices by
    itself. The memory is the time of liftoff and the memory of the regulator.
    """

    def __init__(self, regulator: Controller, time: np.ndarray, up: np.ndarray, omega: np.ndarray, command: np.ndarray):
        """
        Args:
            regulator: without integral action, which would hide a constant difference.
            time: (N,) s since liftoff.
            up: (N, 3) the direction away from the ground in body axes.
            omega: (N, 2) rad/s about body x and y.
            command: (N, 2) nozzle deflection, rad.
        """
        super().__init__()
        self.regulator, self.dt = regulator, regulator.dt
        self.memory_size = 1 + regulator.memory_size
        self.record = Table1D(time, np.column_stack([up, omega, command]))
        self.register_buffer("zenith", torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64))

    @classmethod
    def from_log(cls, log: FlightLog, vehicle: "Vehicle", *, dt: float) -> "FollowRecord":
        """``log`` has to have everything in ``NEEDED``."""
        signals = {name: thin(log.signals[name], 1.0 / dt) for name in NEEDED}
        time = signals["gimbal_command.x"].time
        columns = {name: np.interp(time, s.time, s.value) for name, s in signals.items()}
        x, y, z, w = (columns[f"quaternion.{c}"] for c in "xyzw")
        up = np.column_stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
        regulator = build_controller(LqrSpec(integral_max_deg_s=0.0), vehicle, dt=dt)
        return cls(regulator, time - log.liftoff.time, up, np.column_stack([columns["omega.x"], columns["omega.y"]]),
                   np.column_stack([columns["gimbal_command.x"], columns["gimbal_command.y"]]))

    def initial_memory(self, batch: int, *, device=None, dtype=None) -> Tensor:
        waiting = torch.full((batch, 1), NEVER, device=device, dtype=dtype)
        return torch.cat([waiting, self.regulator.initial_memory(batch, device=device, dtype=dtype)], dim=-1)

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        """``ref`` is ignored: where to point is what the record says."""
        liftoff, inner = memory[:, :1], memory[:, 1:]
        climb, push = nav.velocity[:, 2:3], (nav.accel[:, 2:3] - G0).clamp_min(1.0)
        liftoff = torch.where((liftoff >= NEVER) & (climb > _MOVING), nav.time - climb / push, liftoff)
        up, omega, command = self.record(torch.where(liftoff < NEVER, nav.time - liftoff, 0.0)).split([3, 2, 2], dim=-1)
        # The attitude in which the ground lies where the record has it, reached from the present one without a roll.
        turn = quat_from_two_vectors(up, quat_rotate_inv(nav.quat, self.zenith.expand_as(up)))
        wanted = Reference(quat_mul(nav.quat, turn), torch.cat([omega, nav.omega[:, 2:]], dim=-1))
        correction, inner = self.regulator(nav, wanted, inner)
        return torch.cat([command + correction[:, :2], correction[:, 2:]], dim=-1), torch.cat([liftoff, inner], dim=-1)
