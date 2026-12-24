"""What a controller does about a tilt, for people to look at.

A trained network says nothing by itself. Shown as the nozzle angle it commands over tilt and tilt rate, it can
be compared with a PID, whose picture is known: parallel stripes, as steep as the ratio of its gains.

::

    law = control_law(controller, vehicle, facts)
    law.command[k, 0]       # nozzle angle against a tilt toward body x, at the moment law.time[k]
    law.gains[k, 0]         # and the kp and kd of the PID that is most like it close to upright
    law.centre[k, 0]        # the tilt at which it leaves the nozzle centred, where the rocket ends up

Controllers remember things: earlier observations, their last action, the state of a filter. So a point of the
picture is not one evaluation but the end of a short flight in which the rocket has turned at the same rate all the time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ..control.base import Controller, NavState, Reference
from ..control.linearize import reference_plant, vertical_flight
from ..core.constants import G0
from ..core.math3d import quat_exp
from .policy import PolicyController, VehicleFacts

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

MOMENTS = (0.03, 0.25, 0.5, 0.75, 0.95)     # of the burn
LARGEST_TILT = math.radians(12.0)
LARGEST_RATE = math.radians(60.0)
_POINTS = 41                                # along each axis
_RUN_UP = 10                                # ticks before the one that counts, beyond those that the policy looks back
_RECURRENT = 40                             # the same for a network with a memory of its own
_CLOSE = (math.radians(2.5), math.radians(12.0))    # tilt and rate within which a controller works most of the time
_SAMPLES = 7                                        # along each of them, to measure the gains with


@dataclass
class ControlLaw:
    """Angles are positive for a rocket that leans toward an axis, or turns that way, and for a nozzle that pushes it back."""

    time: np.ndarray        # (M,) s since the steered motor lit
    tilt: np.ndarray        # (A,) rad
    rate: np.ndarray        # (R,) rad/s
    command: np.ndarray     # (M, 2, R, A) rad, within the limit of the gimbal, for tilts toward body x and toward body y
    gains: np.ndarray       # (M, 2, 2) nozzle angle per tilt, and per tilt rate (s), close to upright
    centre: np.ndarray      # (M, 2) rad, tilt without a rate at which the nozzle is centred; NaN if there is none in the picture


@torch.no_grad()
def control_law(controller: Controller, vehicle: "Vehicle", facts: VehicleFacts, *, points: int = _POINTS) -> ControlLaw:
    """
    Args:
        controller: a classical one or a policy.
        vehicle: the rocket, whose nominal flight tells speed and height at every moment.
        facts: burn time, control period and gimbal limit.
    """
    time = facts.burn_time * np.array(MOMENTS)
    tilt, rate = np.linspace(-LARGEST_TILT, LARGEST_TILT, points), np.linspace(-LARGEST_RATE, LARGEST_RATE, points)
    picture = [(a, r) for r in rate for a in tilt]
    close = [(a, r) for r in np.linspace(-_CLOSE[1], _CLOSE[1], _SAMPLES) for a in np.linspace(-_CLOSE[0], _CLOSE[0], _SAMPLES)]
    cases = torch.tensor(picture + close, dtype=torch.float64)
    commands, planes = np.empty((len(time), 2, len(picture))), np.empty((len(time), 2, 3))
    for k, state in enumerate(_nominal(vehicle, facts, time)):
        for axis in range(2):
            command = _respond(controller, facts, state, cases, axis)
            commands[k, axis], planes[k, axis] = command[: len(picture)], _plane(np.array(close), command[len(picture) :], facts.gimbal_limit)
    offset, gains = planes[..., 0], planes[..., 1:]
    centre = np.divide(-offset, gains[..., 0], out=np.full(offset.shape, np.nan), where=np.abs(offset) < LARGEST_TILT * np.abs(gains[..., 0]))
    return ControlLaw(time, tilt, rate, commands.reshape(len(time), 2, points, points), gains, centre)


def _plane(cases: np.ndarray, command: np.ndarray, limit: float) -> np.ndarray:
    """Offset, gain on tilt and gain on rate of the plane that comes closest to the ``command`` (N,) for ``cases`` (N, 2).

    The slope at a single point would say little about a network, which may be flat or steep just there. Commands at the
    limit are left out: they say that the gimbal can do no more, not how hard the controller pushes.
    """
    free = np.abs(command) < 0.98 * limit
    rows = free if free.sum() >= 10 else np.ones_like(free)
    return np.linalg.lstsq(np.column_stack([np.ones(rows.sum()), cases[rows]]), command[rows], rcond=None)[0]


def _nominal(vehicle: "Vehicle", facts: VehicleFacts, time: np.ndarray) -> list[NavState]:
    """What the flight computer would believe at these moments of an undisturbed flight, one row each."""
    clock = facts.ignition_delay + time
    if facts.landing is not None:
        return [_descent(facts, float(t), float(s)) for t, s in zip(clock, 1.0 - time / facts.burn_time)]
    flight = vertical_flight(vehicle, clock)
    force = reference_plant(vehicle).evaluate(flight.time, flight.state, flight.command, flight.ctx).specific_force_b
    upright, still = flight.state.new_tensor([[0.0, 0.0, 0.0, 1.0]]), flight.state.new_zeros(1, 3)
    return [
        NavState(flight.time[k : k + 1], upright, still, force[k : k + 1], flight.state[k : k + 1, 2:3], flight.state[k : k + 1, 7:10], flight.state[k : k + 1, :3])
        for k in range(len(time))
    ]


def _descent(facts: VehicleFacts, clock: float, left: float) -> NavState:
    """The same for a landing burn, of which the share ``left`` is still to come: it slows down evenly until it stands on the ground."""
    burn = facts.landing
    speed = left * float(np.median(burn.speeds[:-1]))
    height = burn.centre + left * float(np.interp(speed, burn.speeds[:-1], burn.heights[:-1]))
    row = lambda *values: torch.tensor([values], dtype=torch.float64)  # noqa: E731
    return NavState(row(clock), row(0.0, 0.0, 0.0, 1.0), row(0.0, 0.0, 0.0), row(0.0, 0.0, G0), row(height), row(0.0, 0.0, -speed), row(0.0, 0.0, height))


def _respond(controller: Controller, facts: VehicleFacts, state: NavState, cases: Tensor, axis: int) -> np.ndarray:
    """Nozzle angles (N,) that push back rockets with the tilts and rates in ``cases`` (N, 2)."""
    count, like = len(cases), next(controller.parameters(), cases)
    tilt, rate = cases[:, :1], cases[:, 1:]
    # Leaning toward +x is a rotation about +y, leaning toward +y one about -x.
    turn = cases.new_tensor([[0.0, 1.0, 0.0]] if axis == 0 else [[-1.0, 0.0, 0.0]])
    memory = _memory(controller, count, like)
    ticks = _RUN_UP
    if isinstance(controller, PolicyController):
        ticks = _RECURRENT if controller.actor.memory_size else _RUN_UP + controller.interface.spec.history
    still = Reference(state.quat.expand(count, -1).to(like), like.new_zeros(count, 3))
    for before in range(ticks, -1, -1):
        ago = before * facts.dt
        nav = NavState(state.time.expand(count, 1) - ago, quat_exp((tilt - ago * rate) * turn), rate * turn,
                       *(v.expand(count, -1) for v in (state.accel, state.altitude, state.velocity, state.position)))
        nav = NavState(**{name: v.to(like) for name, v in vars(nav).items()})
        command, memory = controller(nav, still, memory)
    return command[:, axis].clamp(-facts.gimbal_limit, facts.gimbal_limit).double().cpu().numpy()


def _memory(controller: Controller, count: int, like: Tensor) -> Tensor:
    memory = controller.initial_memory(count, device=like.device, dtype=like.dtype)
    if isinstance(controller, PolicyController):
        memory[:, 0] = 0.0      # the motor burns, also for a policy that would have to light it first
    return memory
