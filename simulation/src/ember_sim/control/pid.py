"""The attitude PID of the flight computer, batched and differentiable.

Tick for tick the arithmetic of ``PidController`` and ``Pid`` in ``firmware/flight_computer/src/control``:
derivative on the measurement by backward difference and none on the first tick, integral stored as
a deflection and clamped, output clamped to the range of the gimbal. The setpoint is zero and the
measurement is the tilt vector. Outputs are in the convention of the simulator: ``dy`` is the
firmware's ``y_deg`` and ``dx`` its ``-x_deg``.

There is one difference. The firmware reads the tilt off the attitude quaternion as ``2 (q_x, q_y)``.
Once the rocket has rolled by an angle ``r``, that vector points ``r / 2`` away from the tilt in body
axes, and the correction with it, which costs ``r / 2`` of phase margin. Here the tilt is right at any
roll angle.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

from ..core.interp import Table1D
from ..core.math3d import body_axis_w, quat_rotate_inv
from ..spec.control import PidSpec
from .base import Controller, NavState, Reference
from .linearize import burn_model, require_gimbal

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

_KNOTS = 40             # points of the authority schedule
_LARGEST_SCALE = 4.0    # of a scheduled gain over its burn average, while the motor hardly pushes


def tilt_vector(nav: NavState, ref: Reference) -> Tensor:
    """(B, 2) rad, tilt of the nose away from where the reference wants it: the shortest rotation from
    there to where it is, about body x and y, with length ``2 sin(angle / 2)`` as in the firmware.

    Only the direction of the nose counts, because a gimbal cannot do anything about roll."""
    wanted = quat_rotate_inv(nav.quat, body_axis_w(ref.quat))
    x, y, z = wanted.split(1, dim=-1)
    return torch.cat([y, -x], dim=-1) / torch.sqrt((0.5 + 0.5 * z).clamp_min(1e-6))


def nozzle_for(turn: Tensor, channels: int) -> Tensor:
    """Plant command (B, channels) that turns the rocket about body (x, y) with nozzle angles ``turn`` (B, 2)."""
    x, y = turn.split(1, dim=-1)
    return torch.cat([-y, x, turn.new_zeros(turn.shape[0], channels - 2)], dim=-1)


class PidController(Controller):
    """One PID for the tilt about body x, one for body y, with equal gains.

    ``kp``, ``ki`` and ``kd`` are parameters: nozzle angle per tilt, per tilt and second, and per
    tilt rate. Replace them with (B, 1) tensors, for instance through ``torch.func.functional_call``,
    to fly every row of a batch with its own gains.

    The memory is (integral, previous tilt, 1 once running), two axes for the first two.
    """

    memory_size = 5

    def __init__(self, kp: float, ki: float, kd: float, *, integral_limit: float, limit: float, dt: float, channels: int = 2,
                 schedule: Table1D | None = None):
        """
        Args:
            integral_limit: largest contribution of the integral, rad.
            limit: largest command, rad.
            channels: width of the plant input; everything after the nozzle stays zero.
            schedule: factor on all three gains against time, s.
        """
        super().__init__()
        self.dt, self.channels = dt, channels
        self.integral_limit, self.limit = integral_limit, limit
        self.kp, self.ki, self.kd = (nn.Parameter(torch.tensor(float(k), dtype=torch.float64)) for k in (kp, ki, kd))
        self.schedule = schedule

    @classmethod
    def from_spec(cls, spec: PidSpec, vehicle: "Vehicle", *, dt: float) -> "PidController":
        return cls(
            spec.kp, spec.ki, spec.kd, integral_limit=math.radians(spec.integral_limit_deg), limit=math.radians(require_gimbal(vehicle).limit_deg),
            dt=dt, channels=vehicle.plant.controls.dim, schedule=authority_schedule(vehicle) if spec.schedule == "authority" else None,
        )

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        integral, previous, running = memory.split([2, 2, 1], dim=-1)
        tilt = tilt_vector(nav, ref)
        scale = 1.0 if self.schedule is None else self.schedule(nav.time)
        integral = (integral - scale * self.ki * self.dt * tilt).clamp(-self.integral_limit, self.integral_limit)
        tilt_rate = running * (tilt - previous) / self.dt
        turn = (integral - scale * (self.kp * tilt + self.kd * tilt_rate)).clamp(-self.limit, self.limit)
        return nozzle_for(turn, self.channels), torch.cat([integral, tilt, torch.ones_like(running)], dim=-1)

    def gain_schedule(self) -> dict[str, np.ndarray]:
        """Gains against ``time`` (s since the launch command), for plots."""
        time, scale = (np.zeros(1), np.ones(1)) if self.schedule is None else (self.schedule.axis.x.cpu().numpy(), self.schedule.y[:, 0].cpu().numpy())
        return {"time": time, **{name: getattr(self, name).item() * scale for name in ("kp", "ki", "kd")}}


def authority_schedule(vehicle: "Vehicle") -> Table1D:
    """Factor on the gains that keeps the loop gain constant while the motor burns.

    The rocket answers a nozzle angle with the angular acceleration thrust times lever arm over
    inertia. The factor is the average of that over the burn divided by its present value, so the
    gains keep their meaning.
    """
    model = burn_model(vehicle, _KNOTS)
    authority = model.authority().mean(axis=1)
    average = np.trapezoid(authority, model.time) / (model.time[-1] - model.time[0])
    return Table1D(model.time, average / np.maximum(authority, average / _LARGEST_SCALE))
