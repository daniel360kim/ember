"""Planar cuts through the computed flow, for drawing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from ..solution import FieldSlice
from .voxel import Grid

_ROWS = 160             # points of a cross-section along each side
_SECTIONS = 9           # cross-sections along the body


@dataclass
class Block:
    """Flow on one grid in solver axes, as float arrays over its cells."""

    grid: Grid
    air: np.ndarray             # cells that are not in the body
    velocity: np.ndarray        # (3, nx, ny, nz) over the free-stream speed
    cp: np.ndarray
    mach: np.ndarray

    def fields(self) -> dict[str, np.ndarray]:
        """Components of "velocity", "cp", "mach" and "vorticity" (1/m, over the free-stream speed).

        Cells in the body repeat the nearest air, so that neither interpolation nor differences
        across the wall see the inside.
        """
        nearest = tuple(distance_transform_edt(~self.air, return_distances=False, return_indices=True))
        velocity = self.velocity[(slice(None), *nearest)]
        slope = [np.gradient(v, *self.grid.centres) for v in velocity]                  # slope[i][j] = dv_i / dx_j
        curl = np.stack([slope[2][1] - slope[1][2], slope[0][2] - slope[2][0], slope[1][0] - slope[0][1]])
        return {"velocity": velocity, "cp": self.cp[nearest][None], "mach": self.mach[nearest][None], "vorticity": curl}


class FlowField:
    """The flow on nested blocks, finest last, sampled anywhere."""

    def __init__(self, blocks: list[Block], *, symmetric: bool):
        self.symmetric = symmetric
        self._blocks = [(b, b.fields()) for b in blocks]

    def sample(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """Fields at (N, 3) points in solver axes, (N, components); NaN in the body and outside the grid."""
        mirrored = self.symmetric & (points[:, 1] < 0.0)
        at = np.where(mirrored[:, None], points * [1.0, -1.0, 1.0], points)
        out: dict[str, np.ndarray] = {}
        for block, fields in self._blocks:
            low, high = (np.array([c[end] for c in block.grid.centres]) for end in (0, -1))
            if self.symmetric:
                low[1] = 0.0                                            # up to the plane itself nothing changes
            inside = np.flatnonzero(((at >= low) & (at <= high)).all(1))
            index = np.stack([np.interp(at[inside, d], c, np.arange(len(c))) for d, c in enumerate(block.grid.centres)])
            body = ~block.air[tuple(np.rint(index).astype(int))]
            for name, field in fields.items():
                value = np.stack([map_coordinates(f, index, order=1) for f in field], axis=1)
                value[body] = np.nan
                out.setdefault(name, np.full((len(points), len(field)), np.nan))[inside] = value
        for name, sign in (("velocity", [1.0, -1.0, 1.0]), ("vorticity", [-1.0, 1.0, -1.0])):       # vorticity is an axial vector
            out[name][mirrored] *= sign
        return out

    def slice(self, name: str, origin: np.ndarray, across: np.ndarray, up: np.ndarray, shape: tuple[int, int], turn: np.ndarray) -> FieldSlice:
        """Plane of ``shape`` (rows, columns) points from ``origin`` with steps ``across`` and ``up`` in solver
        axes, given back in the body axes that ``turn`` (3, 3) leads to."""
        j, i = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        points = origin + i.reshape(-1, 1) * across + j.reshape(-1, 1) * up
        fields = {}
        for key, value in self.sample(points).items():
            value = value @ turn.T if value.shape[1] == 3 else value
            fields[key] = value.reshape(*shape, -1).squeeze(-1) if value.shape[1] == 1 else value.reshape(*shape, 3)
        return FieldSlice(name, turn @ origin, turn @ across, turn @ up, {k: v.astype(np.float32) for k, v in fields.items()})


def standard_slices(field: FlowField, low: np.ndarray, high: np.ndarray, width: float, spacing: float, turn: np.ndarray) -> list[FieldSlice]:
    """The pitch plane and cross-sections from the nose to one body width behind the base.

    ``low`` and ``high`` bound the body in solver axes and ``width`` is its diameter, m. Columns of the
    pitch plane run downstream, rows the way the crossflow blows.
    """
    ahead, side, behind = 1.0 * width, 1.0 * width, 3.0 * width
    reach = np.array([high[0] + side, -(low[0] - side)])
    step = max(spacing, (high[2] - low[2] + ahead + behind) / 900.0)
    shape = int(round(reach.sum() / step)) + 1, int(round((high[2] - low[2] + ahead + behind) / step)) + 1
    slices = [field.slice("pitch plane", np.array([reach[0], 0.0, high[2] + ahead]), np.array([0.0, 0.0, -step]), np.array([-step, 0.0, 0.0]), shape, turn)]

    half = max(np.abs([low[0], high[0], low[1], high[1]])) + 0.75 * width
    step = max(spacing, 2.0 * half / _ROWS)
    count = int(round(2.0 * half / step)) + 1
    for z in np.linspace(high[2] - 0.05 * (high[2] - low[2]), low[2] - width, _SECTIONS):
        slices.append(field.slice(f"z = {z:.3g} m", np.array([-half, -half, z]), np.array([step, 0.0, 0.0]), np.array([0.0, step, 0.0]), (count, count), turn))
    return slices
