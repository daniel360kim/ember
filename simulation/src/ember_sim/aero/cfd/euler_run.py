"""The Euler solver applied to a problem.

An inviscid flow cannot leave the edge of a base the way air does: it speeds up around the corner,
and what pressure it leaves on the base depends on the grid. The dead air behind a real base acts on
the outer flow much like a continued cylinder, so the solver is given one. The base drag comes
from the engineering model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ...core.constants import GAMMA_AIR as GAMMA
from ...geometry.mesh import BASE
from ...geometry.model import TriMesh
from .euler import GHOST, EulerSolver
from .fields import Block
from .grids import stretched_edges
from .problem import Problem
from .voxel import crossings

_SLOWEST = 0.17                 # Mach number; slower flows settle ever more slowly, and loads differ by 1 / sqrt(1 - M^2), 1.5%
_NARROWEST = 0.1                # radius of a base in diameters of the body; smaller flat ends are edges of fins
_CORNERS = 96                   # of a cylinder
_COARSEST = 1.4                 # cells across the body on the coarsest grid of the multigrid cycle, or up to twice as many
_BYTES = 450                    # per cell at the peak, during set-up, measured on a CPU


class EulerRun:
    """See ``run.FlowSolver``."""

    source = "euler"
    friction_resolved = False
    steps_per_call = 1
    window = 12
    limit = 300

    def __init__(self, problem: Problem):
        self._mach, self._speed = problem.case.mach, max(problem.case.mach, _SLOWEST)
        coarser = int(np.log2(problem.case.cells_per_diameter / _COARSEST))
        edges = stretched_edges(problem.mesh, problem.spacing, problem.case.far * problem.width, multiple=2**coarser, symmetric=problem.symmetric)
        self.cells = int(np.prod([len(e) - 1 for e in edges]))
        problem.require(self.cells, _BYTES)
        ends = flat_ends(problem.mesh, _NARROWEST * problem.width)
        tails = ends if problem.nose_first else []
        self.base = "covered" if tails else "doubtful" if ends and problem.reference.flow[2] < 0.0 else "solved"
        beyond = 2.0 * edges[2][0] - edges[2][1]
        self._solver = EulerSolver(with_tails(problem.mesh, tails, beyond), edges, self._speed, problem.reference.flow, symmetric=problem.symmetric,
                                   device=problem.device, dtype=problem.dtype, levels=coarser + 1)
        self._level = self._solver.levels[0]
        self._body = np.arange(len(self._level.point))          # pieces of wall that are not on a tail
        for e in tails:
            self._body = self._body[~e.has_behind(self._level.point[self._body], problem.spacing)]
        self.point, self.area = self._level.point[self._body], self._level.area[self._body]
        self.notes = ["the dead air behind the base is replaced by a cylinder, which does not pull at it"] if tails else []
        self.residual = np.inf

    def advance(self) -> None:
        self._solver.advance()
        self.residual = self._solver.residual

    def surface(self) -> np.ndarray:
        pressure = self._level.wall_pressure(self._level.primitive(self._solver.state)).cpu().double().numpy()[self._body]
        return (pressure[None] - 1.0 / GAMMA) / (0.5 * self._speed**2)

    def blocks(self) -> list[Block]:
        inner = (slice(None), *[slice(GHOST, -GHOST)] * 3)
        rho, *velocity, pressure = self._level.primitive(self._solver.state)[inner].cpu().numpy()
        velocity = np.stack(velocity)
        mach = np.sqrt((velocity**2).sum(0) * rho / (GAMMA * pressure)) * (self._mach / self._speed)
        return [Block(self._level.grid, self._level.air, velocity / self._speed, (pressure - 1.0 / GAMMA) / (0.5 * self._speed**2), mach)]


@dataclass
class FlatEnd:
    """The largest disc around the centre of a flat face that looks aft."""

    centre: np.ndarray          # (2,) m
    radius: float               # m
    station: float              # m

    def has_behind(self, point: np.ndarray, reach: float) -> np.ndarray:
        """Which points (N, 3) lie on the cylinder that continues the disc, to within ``reach`` (m)."""
        off = np.linalg.norm(point[:, :2] - self.centre, axis=1)
        return (off < self.radius + reach) & (point[:, 2] < self.station - 1e-3 * reach)


def flat_ends(mesh: TriMesh, narrowest: float) -> list[FlatEnd]:
    """The bases of a body: flat faces that look aft into the open and are wider than ``narrowest`` (radius, m).

    The blunt trailing edges of fins may be one face with the base. The disc leaves them out.
    """
    corner = mesh.vertices[mesh.faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    flat = normal[:, 2] < -0.999 * np.linalg.norm(normal, axis=1)
    if BASE in mesh.groups:
        flat[: mesh.groups[BASE][0]] = flat[mesh.groups[BASE][1] :] = False
    if not flat.any():
        return []
    # Faces belong together if they share corners, whose copies differ by rounding at most.
    tiny = 1e-6 * np.ptp(mesh.vertices[:, 2])
    place, face = np.unique(np.round(corner[flat].reshape(-1, 3) / tiny).astype(np.int64), axis=0, return_inverse=True)
    place, face = place * tiny, face.reshape(-1, 3)
    side = np.stack([face, np.roll(face, -1, axis=1)], axis=2).reshape(-1, 2)
    label = connected_components(coo_matrix((np.ones(len(side)), side.T), shape=(len(place),) * 2), directed=False)[1]
    key, back = side @ [len(place), 1], side @ [1, len(place)]
    rim = side[~np.isin(key, back)]                                     # sides of one triangle only
    out = []
    for k in range(label.max() + 1):
        mine = label[face[:, 0]] == k
        centre = np.average(place[face[mine]].mean(1), axis=0, weights=-normal[flat][mine, 2])
        a, b = (place[rim[label[rim[:, 0]] == k, end], :2] - centre[:2] for end in (0, 1))
        way = b - a
        nearest = a + np.clip(-(a * way).sum(1) / (way**2).sum(1), 0.0, 1.0)[:, None] * way
        end = FlatEnd(centre[:2], float(np.linalg.norm(nearest, axis=1).min()), float(centre[2]))
        if end.radius > narrowest and _in_the_open(mesh, end, 10.0 * tiny):
            out.append(end)
    return out


def _in_the_open(mesh: TriMesh, end: FlatEnd, tolerance: float) -> bool:
    """Whether no part of the body lies behind the disc, as the lower stage does behind a step in diameter."""
    turn = 0.25 * np.pi * np.arange(8) + 0.1
    around = end.centre + 0.9 * end.radius * np.stack([np.cos(turn), np.sin(turn)], axis=1)
    points = np.vstack([end.centre, around]) + 1e-3 * end.radius
    x, y = np.unique(points[:, 0]), np.unique(points[:, 1])
    hit = crossings(mesh, 2, x, y)
    behind = np.zeros((len(x), len(y)), bool)
    lower = hit.depth < end.station - tolerance
    behind[hit.i[lower], hit.j[lower]] = True
    return not behind[np.searchsorted(x, points[:, 0]), np.searchsorted(y, points[:, 1])].any()


def with_tails(mesh: TriMesh, ends: list[FlatEnd], down_to: float) -> TriMesh:
    """The mesh with a closed cylinder behind each of ``ends``, from just inside the body to station ``down_to`` (m)."""
    turn = 2.0 * np.pi * np.arange(_CORNERS) / _CORNERS
    circle = np.vstack([np.stack([np.cos(turn), np.sin(turn)], axis=1), np.zeros(2)])
    k, n = np.arange(_CORNERS), _CORNERS + 1                            # corners of a circle and its centre
    j = np.roll(k, -1)
    middle = np.full(_CORNERS, _CORNERS)
    tube = np.concatenate([np.stack(q, axis=1) for q in ((k, j, n + j), (k, n + j, n + k), (middle, j, k), (n + middle, n + k, n + j))])
    vertices, faces = [mesh.vertices], [mesh.faces]
    for m, e in enumerate(ends):
        xy, inside = e.centre + e.radius * circle, e.station + 1e-3 * np.ptp(mesh.vertices[:, 2])
        vertices += [np.column_stack([xy, np.full(n, z)]) for z in (down_to, inside)]
        faces.append(len(mesh.vertices) + 2 * n * m + tube)
    return TriMesh(np.concatenate(vertices), np.concatenate(faces))
