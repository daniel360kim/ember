"""Stretched grids around a body, and whether a grid fits into memory."""

from __future__ import annotations

import os

import numpy as np
import torch
from scipy.optimize import brentq

from ...geometry.model import TriMesh

GROWTH = 1.2                # largest ratio of neighbouring cells away from the body
_MARGIN = 3                 # cells of full resolution beside the body
_LONGEST = 3.0              # cells along the axis where the body is cylindrical, in units of the finest
_LENGTHENING = 0.15         # change of cell length per cell length along the axis
_SLOPE = 0.3                # surfaces inclined to the axis by more than this get the finest cells


def stretched_edges(mesh: TriMesh, spacing: float, far: float, *, multiple: int, symmetric: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell boundaries along x, y and z: cells of ``spacing`` around the body that grow outward.

    Lines along the axis follow the slope of the surface: they are dense at the nose, at steps, at fin
    edges and at the base, and up to three times wider in between. The outer boundary is ``far`` (m)
    from the body. The number of cells along each axis is divisible by ``multiple``; cells added for
    that make the grid grow more slowly. A body that is its own mirror image gets a grid that is too.
    """
    low, high = mesh.vertices.min(0), mesh.vertices.max(0)
    enough = int(np.ceil(np.log1p(far * (GROWTH - 1.0) / (spacing * GROWTH)) / np.log(GROWTH)))
    out = []
    for d in range(3):
        half = d == 1 and symmetric
        if d == 2:
            core = _axial(mesh, spacing)
        else:
            first = 0.0 if half else np.floor(low[d] / spacing + 1e-6) - _MARGIN
            core = spacing * np.arange(first, np.ceil(high[d] / spacing - 1e-6) + _MARGIN + 1)
        spare = -(len(core) - 1 + (1 if half else 2) * enough) % multiple
        below = np.empty(0) if half else core[0] - _growing(spacing, far, enough + spare // 2)[::-1]
        above = core[-1] + _growing(spacing, far, enough + (spare if half else spare - spare // 2))
        out.append(np.concatenate([below, core, above]))
    return tuple(out)


def _growing(first: float, distance: float, count: int) -> np.ndarray:
    """Distances of ``count`` lines that reach ``distance``, each interval longer than the last by the same ratio."""
    excess = lambda ratio: first * np.sum(ratio ** np.arange(1, count + 1)) - distance  # noqa: E731
    ratio = 1.0 if excess(1.0) >= 0.0 else brentq(excess, 1.0, GROWTH + 1e-6)
    return np.cumsum(first * ratio ** np.arange(1, count + 1))


def _axial(mesh: TriMesh, spacing: float) -> np.ndarray:
    corner = mesh.vertices[mesh.faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    slope = np.abs(normal[:, 2]) / np.maximum(np.linalg.norm(normal, axis=1), 1e-300)
    z = np.linspace(corner[..., 2].min(), corner[..., 2].max(), 4001)
    length = np.full(len(z), _LONGEST)
    length[[0, -1]] = 1.0
    start, stop = np.searchsorted(z, corner[..., 2].min(1), side="right") - 1, np.searchsorted(z, corner[..., 2].max(1)) + 1
    wanted = np.clip(_SLOPE / np.maximum(slope, 1e-9), 1.0, _LONGEST)
    for level in np.linspace(1.0, _LONGEST, 9)[:-1]:
        steep = wanted <= level + 0.5 * (_LONGEST - 1.0) / 8.0
        covered = np.zeros(len(z) + 1)
        np.add.at(covered, start[steep], 1)
        np.add.at(covered, np.minimum(stop[steep], len(z)), -1)
        length = np.where(np.cumsum(covered)[:-1] > 0, np.minimum(length, level), length)
    # No cell may be much longer than its neighbour.
    x = _LENGTHENING * z / spacing
    length = np.minimum.accumulate(length - x) + x
    length = np.minimum.accumulate((length + x)[::-1])[::-1] - x
    count = np.concatenate([[0.0], np.cumsum(np.diff(z) * 0.5 * (1.0 / length[1:] + 1.0 / length[:-1]))]) / spacing
    cells = int(np.ceil(count[-1]))
    return np.interp(np.arange(cells + 1) * count[-1] / cells, count, z)


def available_memory(device: torch.device) -> int | None:
    """Bytes that can still be allocated on a device, or None where that cannot be found out."""
    if device.type == "cuda":
        return torch.cuda.mem_get_info(device)[0]
    if device.type == "mps":
        return torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            return next(1024 * int(line.split()[1]) for line in f if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        pass
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2        # macOS: assume half of it is free
    except (AttributeError, ValueError, OSError):
        return None
