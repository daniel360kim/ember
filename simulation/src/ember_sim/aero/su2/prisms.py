"""Layers of prisms that resolve the boundary layer on a triangulated skin.

Every point of the skin sends out one straight grid line, and all lines carry the same number of
points. The work is in choosing directions and heights so that no prism folds over:

* A line points as far away from all triangles around its foot as possible.
* In the concave corner between fin and body lines would cross. Around it they are turned toward the
  bisector of the corner, and the layers are thinner.
* Layers are at most a few times as high as the triangles are wide.
* Whatever still folds is made lower until it does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .meridian import Layers
from .meshfile import MeshingError

_WIDE = 10.0                    # largest height of the layers over the edge length
_CORNER = 4.0                   # the same in a concave corner
_SPREAD = 0.3                   # how fast layers may thicken along the skin
_HOLLOW = np.radians(20.0)      # a concave edge sharper than this turns the lines around it


@dataclass(frozen=True)
class GridLines:
    """One straight line per point of the skin."""

    direction: np.ndarray       # (N, 3) unit vectors
    levels: np.ndarray          # (N, K + 1) distance of its points from the skin, m


def grid_lines(points: np.ndarray, triangles: np.ndarray, size: np.ndarray, layers: Layers, rim: np.ndarray) -> GridLines:
    """Directions and heights of the grid lines.

    ``size`` is the edge length around every point and ``rim`` marks the points that have to stay in
    the plane y = 0. Raises MeshingError if some triangles cannot carry layers.
    """
    normal = _normals(points, triangles)
    direction = _away_from(triangles, normal, rim)
    if (np.einsum("ij,ikj->ik", normal, direction[triangles]) < 0.02).any():
        raise MeshingError("a corner of the skin is too sharp for layers of cells; thicken the edge there or use turbulence='euler'")
    edges, sides = _edges(points, triangles, normal)
    corner = np.zeros(len(points))
    np.maximum.at(corner, edges.ravel(), np.repeat(sides, 2))        # largest concave angle at each point
    limit = np.minimum(np.where(corner > _HOLLOW, _CORNER, _WIDE) * size, layers.thickness)
    height = _spread(limit, edges, points)
    direction = _turned(points, direction, height, corner, rim)
    for _ in range(40):
        lines = GridLines(direction, layers.levels(height))
        folded = _folded(points, triangles, lines)
        if not folded.any():
            return lines
        shorter = np.ones(len(points))
        shorter[triangles[folded]] = 0.7
        height = _spread(height * shorter, edges, points)
    raise MeshingError("the layers of cells on the skin fold over each other; use a finer mesh or turbulence='euler'")


def prisms(points: np.ndarray, triangles: np.ndarray, lines: GridLines, rim_edges: np.ndarray):
    """Stack prisms on the triangles.

    Returns the points, level by level with those of the skin first, the prisms (M K, 6), and the
    quadrilaterals between the lines of ``rim_edges``.
    """
    n, k = len(points), lines.levels.shape[1] - 1
    all_points = (points[None] + lines.levels.T[..., None] * lines.direction[None]).reshape(-1, 3)
    step = n * np.arange(k)[:, None, None]
    cells = np.concatenate([triangles[None] + step, triangles[None] + step + n], axis=2).reshape(-1, 6)
    a, b = rim_edges.T
    quads = (np.stack([a, b, b + n, a + n], axis=1)[None] + step).reshape(-1, 4)
    return all_points, cells, quads


# --- directions -----------------------------------------------------------------------------------


def _normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    p = points[triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _away_from(triangles: np.ndarray, normal: np.ndarray, rim: np.ndarray, steps: int = 200) -> np.ndarray:
    """For every point, the direction with the smallest largest angle to the normals of its triangles.

    That is the centre of the smallest cap that holds the normals. Moving toward the farthest one in
    ever smaller steps finds it (Badoiu and Clarkson, *Smaller core-sets for balls*, 2003).
    """
    corner = triangles.ravel()
    order = np.argsort(corner, kind="stable")
    face = np.repeat(np.arange(len(triangles)), 3)[order]
    owner = corner[order]
    first = np.flatnonzero(np.append(True, np.diff(owner) > 0))
    centre = np.add.reduceat(normal[face], first)
    centre = _unit(centre, rim)
    for k in range(steps):
        along = np.einsum("ij,ij->i", normal[face], centre[owner])
        lowest = np.minimum.reduceat(along, first)
        is_lowest = along == lowest[owner]
        where = np.flatnonzero(is_lowest)
        pick = where[np.append(True, np.diff(owner[where]) > 0)]
        centre = _unit(centre + (normal[face[pick]] - centre) / (k + 2.0), rim)
    return centre


def _unit(v: np.ndarray, rim: np.ndarray) -> np.ndarray:
    v = np.where(rim[:, None], v * [1.0, 0.0, 1.0], v)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _turned(points: np.ndarray, direction: np.ndarray, height: np.ndarray, corner: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """Blend the directions near a concave edge into the one at the edge, which is its bisector.

    Lines of height h beside a corner of angle a do not cross if the turn is spread over 4 a h / pi.
    """
    hollow = np.flatnonzero(corner > _HOLLOW)
    if not len(hollow):
        return direction
    reach = 4.0 / np.pi * corner[hollow] * height[hollow]
    distance, near = cKDTree(points[hollow]).query(points)
    share = np.clip(1.0 - distance / reach[near], 0.0, 1.0)
    bisector = direction[hollow][near]
    share = np.where(np.einsum("ij,ij->i", bisector, direction) > 0.0, share, 0.0)[:, None]
    return _unit((1.0 - share) * direction + share * bisector, rim)


# --- heights --------------------------------------------------------------------------------------


def _edges(points: np.ndarray, triangles: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All edges (E, 2) and the angle by which the skin turns toward the air at each, 0 where it does not."""
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    face = np.tile(np.arange(len(triangles)), 3)
    key = np.sort(directed, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, face = key[order], face[order]
    same = (key[1:] == key[:-1]).all(axis=1)
    f, g = face[:-1][same], face[1:][same]
    centre = points[triangles].mean(axis=1)
    concave = np.einsum("ij,ij->i", centre[g] - centre[f], normal[f]) > 0.0
    angle = np.where(concave, np.arccos(np.clip(np.einsum("ij,ij->i", normal[f], normal[g]), -1.0, 1.0)), 0.0)
    return key[:-1][same], angle


def _spread(limit: np.ndarray, edges: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Largest heights within ``limit`` that differ by at most ``_SPREAD`` times the distance along any edge."""
    a, b = np.concatenate([edges, edges[:, ::-1]]).T
    reach = _SPREAD * np.linalg.norm(points[a] - points[b], axis=1)
    height = limit.copy()
    while True:
        before = height.copy()
        np.minimum.at(height, a, height[b] + reach)
        if np.abs(before - height).max() <= 1e-3 * height.max():
            return height


def _folded(points: np.ndarray, triangles: np.ndarray, lines: GridLines) -> np.ndarray:
    """Triangles over which the prisms turn inside out somewhere between skin and top."""
    foot, direction = points[triangles], lines.direction[triangles]
    bad = np.zeros(len(triangles), bool)
    base = np.linalg.norm(np.cross(foot[:, 1] - foot[:, 0], foot[:, 2] - foot[:, 0]), axis=1)
    top = lines.levels.shape[1] - 1
    for k in (0, top // 2, 3 * top // 4, top):
        p = foot + lines.levels[triangles, k, None] * direction
        area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        bad |= (np.einsum("ij,ikj->ik", area, direction) <= 0.02 * base[:, None]).any(axis=1)
    return bad
