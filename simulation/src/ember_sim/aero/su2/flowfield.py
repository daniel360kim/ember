"""Turning nodal values on the mesh into pictures: surface pressure and planar slices in body axes."""

from __future__ import annotations

import numpy as np

from ...geometry.mesh import weld
from ...geometry.model import TriMesh
from ..solution import FieldSlice
from .case import Su2Case, flow_axes, to_body

_SECTORS = 48           # around a revolved body


def nodal_values(solved: dict[str, np.ndarray], case: Su2Case) -> dict[str, np.ndarray]:
    """Fields worth drawing: "velocity" over the free-stream speed in flow axes (N, 3), "cp" and "mach"."""
    n = len(solved["x"])
    velocity = np.stack([solved.get(f"Velocity_{a}", np.zeros(n)) for a in "xyz"], axis=1)
    if case.solver == "axisymmetric":
        velocity = velocity[:, [0, 2, 1]]       # the meridian plane is drawn as x-z
    mach = solved["Mach"] if "Mach" in solved else case.mach * np.linalg.norm(velocity, axis=1)
    return {"velocity": velocity, "cp": solved["Pressure_Coefficient"], "mach": mach}


# --- skin -----------------------------------------------------------------------------------


def revolved_skin(points: np.ndarray, lines: dict[str, np.ndarray], cp: np.ndarray, length: float) -> tuple[TriMesh, np.ndarray]:
    """Body of revolution from edges (M, 2) of its meridian by name, and the pressure on its faces."""
    turn = 2.0 * np.pi * np.arange(_SECTORS + 1) / _SECTORS
    turn[-1] = 0.0
    edges = np.concatenate(list(lines.values()))
    ring = lambda node: np.stack([points[node, 1, None] * np.cos(turn), points[node, 1, None] * np.sin(turn),  # noqa: E731
                                  np.repeat(length - points[node, 0, None], len(turn), axis=1)], axis=-1)
    fore, aft = ring(edges[:, 0]), ring(edges[:, 1])
    corners = np.stack([fore[:, :-1], aft[:, :-1], aft[:, 1:], fore[:, :-1], aft[:, 1:], fore[:, 1:]], axis=2).reshape(-1, 3)
    skin = weld(corners, np.arange(len(corners)).reshape(-1, 3), np.arange(len(corners) // 3))
    edge = skin.group // (2 * _SECTORS)
    stop = np.searchsorted(edge, np.cumsum([len(e) for e in lines.values()]))
    groups = {name: (int(a), int(b)) for name, a, b in zip(lines, np.append(0, stop[:-1]), stop)}
    return TriMesh(skin.vertices, skin.faces, groups), cp[edges].mean(axis=1)[edge]


def body_skin(points: np.ndarray, faces: dict[str, np.ndarray], cp: np.ndarray, length: float, phi: float, half: bool) -> tuple[TriMesh, np.ndarray]:
    """Skin in body axes from triangles by name, completed by its mirror image if it is only one half, and the pressure on its faces."""
    used, inverse = np.unique(np.concatenate(list(faces.values())), return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    p, value = points[used], cp[used]
    parts = np.split(triangles, np.cumsum([len(f) for f in faces.values()])[:-1])
    if half:
        parts = [np.concatenate([t, t[:, ::-1] + len(p)]) for t in parts]
        p, value = np.concatenate([p, p * [1.0, -1.0, 1.0]]), np.tile(value, 2)
    triangles = np.concatenate(parts)
    stop = np.cumsum([len(t) for t in parts])
    groups = {name: (int(b - len(t)), int(b)) for name, t, b in zip(faces, parts, stop)}
    return TriMesh(to_body(p, length, phi), triangles, groups), value[triangles].mean(axis=1)


# --- slices ---------------------------------------------------------------------------------


def plane_slice(points: np.ndarray, triangles: np.ndarray, values: dict[str, np.ndarray], window: tuple[float, float, float, float], step: float,
                length: float, phi: float, *, mirrored: bool = False) -> FieldSlice:
    """Values in the x-z plane of the flow axes on a square grid, as arrays over body axes.

    Args:
        points: (N, 2) x and z of the nodes.
        triangles: they may overlap in points and edges but not in area. Grid points outside all of
            them, which are those inside the body, become NaN.
        values: nodal scalars (N,) or vectors in flow axes (N, 3).
        window: (x0, x1, z0, z1).
        step: distance of the grid points, m.
        mirrored: only z > 0 was solved; the rest is its mirror image.
    """
    x0, x1, z0, z1 = window
    nx, nz = int(np.ceil((x1 - x0) / step)) + 1, int(np.ceil((z1 - z0) / step)) + 1
    z0 = 0.5 * (z0 + z1 - (nz - 1) * step)
    x, z = x0 + step * np.arange(nx), z0 + step * np.arange(nz)
    table = np.column_stack(list(values.values()))
    grid = _rasterized(points, triangles, table, x, np.abs(z) if mirrored else z)
    fields, k = {}, 0
    for name, v in values.items():
        if v.ndim == 1:
            fields[name], k = grid[..., k], k + 1
        else:
            sign = np.where(mirrored & (z < 0.0), -1.0, 1.0)[:, None]
            vector = np.stack([grid[..., k], grid[..., k + 1], grid[..., k + 2] * sign], axis=-1)
            fields[name], k = vector @ flow_axes(phi).T, k + 3
    origin, right, up = to_body(np.array([[x0, 0.0, z0], [x0 + step, 0.0, z0], [x0, 0.0, z0 + step]]), length, phi)
    return FieldSlice("symmetry plane", origin, right - origin, up - origin, fields)


def _rasterized(points: np.ndarray, triangles: np.ndarray, table: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Linear interpolation of nodal values (N, C) at the grid (len(z), len(x)), NaN outside the triangles."""
    out = np.full((len(z), len(x), table.shape[1]), np.nan)
    p = points[triangles]
    order = np.argsort(z)
    low, high = p.min(axis=1), p.max(axis=1)
    i0, i1 = np.searchsorted(x, low[:, 0]), np.searchsorted(x, high[:, 0], side="right")
    j0, j1 = np.searchsorted(z[order], low[:, 1]), np.searchsorted(z[order], high[:, 1], side="right")
    for k in np.flatnonzero((i1 > i0) & (j1 > j0)):
        rows, a = order[j0[k]:j1[k]], p[k]
        u, v = a[1] - a[0], a[2] - a[0]
        area = u[0] * v[1] - u[1] * v[0]
        if area == 0.0:
            continue
        dx, dz = x[i0[k]:i1[k]] - a[0, 0], (z[rows] - a[0, 1])[:, None]
        s, t = (dx * v[1] - dz * v[0]) / area, (u[0] * dz - u[1] * dx) / area
        inside = (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1.0 + 1e-9)
        if inside.any():
            weight = np.stack([1.0 - s - t, s, t], axis=-1)[inside]
            row, column = np.nonzero(inside)
            out[rows[row], i0[k] + column] = weight @ table[triangles[k]]
    return out


def cut_at_plane(points: np.ndarray, tetrahedra: np.ndarray, table: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangles in which tetrahedra meet the plane y = 0: points (K, 2) as x and z, triangles, and values (K, C) at the points."""
    y = points[:, 1]
    above = y[tetrahedra] > 0.0
    count = above.sum(axis=1)
    corners = []
    for n, pairs in ((1, [(0, 1), (0, 2), (0, 3)]), (2, [(0, 2), (0, 3), (1, 3), (0, 2), (1, 3), (1, 2)]), (3, [(0, 3), (1, 3), (2, 3)])):
        chosen = count == n
        ranked = np.take_along_axis(tetrahedra[chosen], np.argsort(~above[chosen], axis=1, kind="stable"), axis=1)     # those above come first
        corners.append(ranked[:, np.array(pairs)].reshape(-1, 2))
    a, b = np.concatenate(corners).T
    t = (y[a] / (y[a] - y[b]))[:, None]
    at = lambda q: q[a] + t * (q[b] - q[a])  # noqa: E731
    return at(points)[:, [0, 2]], np.arange(len(a)).reshape(-1, 3), at(table)
