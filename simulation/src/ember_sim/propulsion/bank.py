"""All motors of a vehicle, evaluated together inside the dynamics."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from ..core.constants import P_SL
from ..core.interp import pchip_slopes
from ..core.params import EpisodeParams
from ..core.types import PropulsionState
from ..spec.vehicle import MotorMount
from .data import MotorData, nozzle_fill

# Table channels: thrust, exhaust fill, propellant mass, CG, transverse and axial inertia,
# then the time derivatives of the last four, then the start time of the row.
_CHANNELS = 11


class MotorBank(nn.Module):
    """Satisfies :class:`~ember_sim.dynamics.interfaces.PropulsionModel` for K motors.

    Every history is a piecewise cubic in time since ignition. One table row per motor holds
    the coefficients of all of them *and of their derivatives*, so a single lookup serves the
    whole propulsion system and rates are the exact derivatives of the values beside them.
    Thrust and exhaust fill are linear between samples. A constant row before ignition and
    another after burnout take the place of "is it burning" branches.

    Args:
        mounts: each mount with its motor. A mount with several ``positions`` contributes one
            motor for each.
        stage_offsets: station of the aft end of each mount's stage in the assembled vehicle,
            m, one per mount.

    Motors are numbered mount by mount; ``mount_index[k]`` is the mount of motor ``k``.
    """

    def __init__(self, mounts: Sequence[tuple[MotorMount, MotorData]], stage_offsets: Sequence[float]):
        super().__init__()
        if len(mounts) != len(stage_offsets):
            raise ValueError(f"{len(mounts)} motor mounts but {len(stage_offsets)} stage offsets; pass one offset per mount")
        cluster = [(i, mount, motor, xy) for i, (mount, motor) in enumerate(mounts) for xy in mount.positions]
        self.motors: tuple[MotorData, ...] = tuple(motor for _, _, motor, _ in cluster)
        self.mount_index: tuple[int, ...] = tuple(i for i, *_ in cluster)
        self.count = len(cluster)

        exits = np.array([mount.nozzle_exit_diameter or motor.exit_diameter for _, mount, motor, _ in cluster], float)
        self._constant("aft_b", [(*xy, stage_offsets[i] + mount.station) for i, mount, _, xy in cluster], (3,))
        self._constant("axis_b", [_thrust_axis(xy, mount.cant_deg) for _, mount, _, xy in cluster], (3,))
        self._constant("exit_radius", 0.5 * exits)
        self._constant("exit_area", 0.25 * math.pi * exits**2)
        self._constant("case_mass", [m.case_mass for m in self.motors])
        self._constant("case_cg", [m.case_cg for m in self.motors])
        self._constant("case_inertia", [m.case_inertia for m in self.motors], (2,))
        self._constant("gimbaled", [mount.gimbal is not None for _, mount, _, _ in cluster])
        self._constant("burn_time", [m.burn_time for m in self.motors])

        rows = max((len(m.time) + 1 for m in self.motors), default=2)
        # A few standard lengths, so that swapping the motor reuses the compiled dynamics.
        rows = 2 ** math.ceil(math.log2(rows))
        knots = np.full((self.count, rows - 1), np.inf)
        table = np.zeros((self.count, rows, 4, _CHANNELS))
        for k, motor in enumerate(self.motors):
            n = len(motor.time)
            knots[k, :n] = motor.time
            table[k, : n + 1] = _motor_rows(motor)
        self._constant("knots", knots, (rows - 1,))
        self._constant("table", table, (4, _CHANNELS))
        self.register_buffer("first_row", torch.arange(self.count) * rows)

    def _constant(self, name: str, values, shape: tuple[int, ...] = ()) -> None:
        self.register_buffer(name, torch.as_tensor(np.asarray(values, float).reshape(-1, *shape), dtype=torch.float64))

    def sample(self, t: Tensor, t_ignite: Tensor, pressure: Tensor, ep: EpisodeParams) -> PropulsionState:
        """State of every motor at time ``t`` (B, 1), for ignition times (B, K) and ambient pressure (B, 1).

        ``burning`` is the fraction of the nozzle exit that the jet fills. It follows thrust up
        to 0.3 of its peak and is 1 beyond, so compare times with ``burn_time`` to detect burnout.
        """
        pace = 1.0 / ep.burn_time_scale
        clock = (t - t_ignite - ep.ignition_delay) * pace  # time on the nominal thrust curve
        row = torch.searchsorted(self.knots, clock.detach().T.contiguous(), right=True).T + self.first_row
        c0, c1, c2, c3 = self.table[row].unbind(-2)
        s = (clock - c0[..., -1]).unsqueeze(-1)  # time into the row
        y = torch.addcmul(c0, s, torch.addcmul(c1, s, torch.addcmul(c2, s, c3)))
        thrust, fill, mass, cg, _, _, mass_rate, cg_rate, _, _, _ = y.unbind(-1)

        load = ep.propellant_mass_scale
        load_rate = load * pace
        force = ep.thrust_scale * pace * thrust + (P_SL - pressure) * self.exit_area * fill
        return PropulsionState(
            thrust=force.clamp_min(0.0),
            mdot=(-load_rate * mass_rate).clamp_min(0.0),
            prop_mass=load * mass,
            prop_cg_z=cg,
            prop_cg_rate=pace * cg_rate,
            prop_inertia=load.unsqueeze(-1) * y[..., 4:6],
            prop_inertia_rate=load_rate.unsqueeze(-1) * y[..., 8:10],
            burning=fill,
        )


def _thrust_axis(xy: tuple[float, float], cant_deg: float) -> tuple[float, float, float]:
    """Unit thrust direction. Outward cant splays the nozzle, so thrust leans to the centreline."""
    offset = math.hypot(*xy)
    if offset == 0.0:
        return 0.0, 0.0, 1.0
    lean = math.sin(math.radians(cant_deg)) / offset
    return -xy[0] * lean, -xy[1] * lean, math.cos(math.radians(cant_deg))


def _motor_rows(motor: MotorData) -> np.ndarray:
    """(N + 1, 4, _CHANNELS) coefficients in time since the start of each row.

    Row 0 holds the loaded motor, rows 1 to N - 1 the burn, row N the spent motor.
    """
    t, h = motor.time, np.diff(motor.time)[:, None]
    switched = np.stack([motor.thrust, nozzle_fill(motor.thrust)], axis=1)
    held = np.column_stack([motor.prop_mass, motor.prop_cg, motor.prop_inertia])
    slope = pchip_slopes(t, held)
    slope[:, 0] = -motor.mass_flow

    rows = np.zeros((len(t) + 1, 4, _CHANNELS))
    burn = rows[1:-1]
    burn[:, 0, :2], burn[:, 1, :2] = switched[:-1], np.diff(switched, axis=0) / h
    secant, d0, d1 = np.diff(held, axis=0) / h, slope[:-1], slope[1:]
    cubic = np.stack([held[:-1], d0, (3.0 * secant - 2.0 * d0 - d1) / h, (d0 + d1 - 2.0 * secant) / h**2], axis=1)
    burn[:, :, 2:6] = cubic
    burn[:, :3, 6:10] = cubic[:, 1:] * np.array([1.0, 2.0, 3.0])[:, None]
    burn[:, 0, 10] = t[:-1]
    rows[0, 0, 2:6], rows[-1, 0, 2:6] = held[0], held[-1]
    return rows
