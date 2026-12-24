"""Where the lines of a Cartesian grid cross a closed triangle surface.

The flow solvers do not mesh the body. All they know about it comes from intersecting grid lines
with its triangles, which is exact, so a fin thinner than a cell still separates the air on its
two sides. This module finds the crossings and works out what the lattice Boltzmann solver needs:
which cell centres lie inside, and where every step from one centre to the next meets the surface.
``cutcell.py`` does the same for the finite-volume solver.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree

from ...geometry.model import TriMesh

_CREASE = np.cos(np.radians(30.0))      # faces that meet at less than this belong to one smooth surface
_CHUNK = 4_000_000                      # pairs of line and triangle tested at once
_LEAK = 0.01                            # share of the lines through the body that may miss one of its faces
_NUDGE = 1e-6 * np.array([0.4142, 0.7321, 0.2361])   # cells; see nudged()


class Grid:
    """Cartesian grid of cells, given by the cell boundaries along x, y and z (m)."""

    def __init__(self, *edges: np.ndarray):
        self.edges = tuple(np.asarray(a, float) for a in edges)
        self.centres = tuple(0.5 * (a[1:] + a[:-1]) for a in self.edges)
        self.widths = tuple(np.diff(a) for a in self.edges)
        self.shape = tuple(len(a) for a in self.centres)

    @classmethod
    def uniform(cls, corner: np.ndarray, spacing: float, shape: tuple[int, int, int]) -> "Grid":
        return cls(*(c + spacing * np.arange(n + 1) for c, n in zip(corner, shape)))

    def points(self, cell: np.ndarray) -> np.ndarray:
        """Centres (L, 3) of cells given by their indices (L, 3)."""
        return np.stack([c[i] for c, i in zip(self.centres, cell.T)], axis=1)


# --- lines against triangles --------------------------------------------------------------------


@dataclass
class Crossings:
    """Where lines meet the surface."""

    face: np.ndarray            # (H,) triangle
    i: np.ndarray               # (H,) index into the first
    j: np.ndarray               # and into the second set of line coordinates
    depth: np.ndarray           # (H,) coordinate along the line
    entering: np.ndarray        # (H,) +1 where the line enters the body, -1 where it leaves


def nudged(mesh: TriMesh, grid: Grid) -> TriMesh:
    """The mesh moved by a millionth of a cell, so that no flat face coincides with grid lines."""
    return TriMesh(mesh.vertices - _NUDGE * min(w.min() for w in grid.widths), mesh.faces)


def crossings(mesh: TriMesh, axis: int, a: np.ndarray, b: np.ndarray) -> Crossings:
    """Crossings of the mesh with the lines along ``axis`` through all pairs of ``a`` and ``b``,
    which are coordinates on the next two axes in cyclic order."""
    return _crossings(mesh.vertices[:, [(axis + 1) % 3, (axis + 2) % 3, axis]], mesh.faces, a, b)


def through_body(mesh: TriMesh, axis: int, a: np.ndarray, b: np.ndarray) -> Crossings:
    """Where the lines of :func:`crossings` enter and leave the body, in ascending order along each line.

    Solids that overlap count as one. Raises ``ValueError`` when lines that enter do not come out
    again; the few that slip through a crack are dropped.
    """
    hit = crossings(mesh, axis, a, b)
    line = hit.i * len(b) + hit.j
    order = np.lexsort((-hit.entering, hit.depth, line))                # solids that touch leave no gap
    line, entering = line[order], hit.entering[order]
    first = np.flatnonzero(np.diff(line, prepend=-1))
    which = np.cumsum(np.diff(line, prepend=-1) != 0) - 1
    inside_of = np.cumsum(entering)                                     # number of solids, plus what earlier lines left over
    inside_of -= (inside_of[first] - entering[first])[which]
    broken = np.bincount(which, inside_of < 0, len(first)) > 0
    broken |= np.append(inside_of[first[1:] - 1], inside_of[-1:]) != 0
    if broken.sum() > _LEAK * len(first):
        raise ValueError(
            "the mesh is not a closed surface with outward normals: lines that enter it do not all come out again. "
            "Repair it, or load the file as a CAD model of a vehicle, which closes gaps"
        )
    keep = order[~broken[which] & (inside_of == (entering > 0))]        # from outside to inside of the first, and back
    return Crossings(*(q[keep] for q in vars(hit).values()))


def expand(count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Owner and running number of the items when owner ``i`` has ``count[i]`` of them."""
    owner = np.repeat(np.arange(len(count)), count)
    return owner, np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)


def _crossings(vertices: np.ndarray, faces: np.ndarray, a: np.ndarray, b: np.ndarray) -> Crossings:
    """Crossings of the lines (a[i], b[j], *) with triangles whose vertices are (a, b, depth).

    The side on which a line passes an edge is always worked out along the edge from the lower to
    the higher vertex number. The two triangles sharing it then agree, and no line slips between.
    """
    tri = vertices[faces]
    low, high = tri.min(1), tri.max(1)
    i0, j0 = np.searchsorted(a, low[:, 0]), np.searchsorted(b, low[:, 1])
    ni = np.searchsorted(a, high[:, 0], side="right") - i0
    nj = np.searchsorted(b, high[:, 1], side="right") - j0
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    candidates = np.flatnonzero((ni * nj > 0) & (normal[:, 2] != 0.0))
    pairs = (ni * nj)[candidates]

    found = [np.empty((0, 3), int)]
    for part in np.split(candidates, np.searchsorted(np.cumsum(pairs), np.arange(_CHUNK, pairs.sum(), _CHUNK))):
        owner, k = expand((ni * nj)[part])
        f = part[owner]
        i, j = i0[f] + k // nj[f], j0[f] + k % nj[f]
        turns = np.zeros(len(f), int)
        for m in range(3):
            v, w = faces[f, m], faces[f, (m + 1) % 3]
            p, q = vertices[np.minimum(v, w)], vertices[np.maximum(v, w)]
            left = (q[:, 0] - p[:, 0]) * (b[j] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (a[i] - p[:, 0]) >= 0.0
            turns += np.where(left == (v < w), 1, -1)
        found.append(np.stack([f, i, j], axis=1)[np.abs(turns) == 3])
    f, i, j = np.concatenate(found).T
    n, p = normal[f], tri[f, 0]
    depth = p[:, 2] - ((a[i] - p[:, 0]) * n[:, 0] + (b[j] - p[:, 1]) * n[:, 1]) / n[:, 2]
    return Crossings(f, i, j, np.clip(depth, low[f, 2], high[f, 2]), np.where(n[:, 2] < 0, 1, -1))


# --- steps between cell centres -----------------------------------------------------------------


@dataclass
class Walls:
    """Steps from the centre of a fluid cell toward a neighbour that end on the surface."""

    cell: np.ndarray            # (L, 3) index of the fluid cell
    direction: np.ndarray       # (L,) index into the directions asked for
    fraction: np.ndarray        # (L,) distance to the surface over the length of the step, 0 to 1
    face: np.ndarray            # (L,) triangle met
    point: np.ndarray           # (L, 3) m, where it is met
    normal: np.ndarray          # (L, 3) unit, out of the body

    def __len__(self) -> int:
        return len(self.cell)

    def __getitem__(self, index: np.ndarray) -> "Walls":
        return Walls(*(getattr(self, f.name)[index] for f in fields(self)))


def immerse(mesh: TriMesh, grid: Grid, directions: np.ndarray) -> tuple[np.ndarray, Walls]:
    """Mask of the cells whose centre lies in the body, and every step that meets its surface.

    ``directions`` (D, 3) are the steps between cells, each together with its opposite. Steps that
    do not follow an axis need cubic cells. Cavities the outer flow cannot reach count as body.
    """
    directions = np.asarray(directions, int)
    mesh = nudged(mesh, grid)
    solid = inside(mesh, grid)
    walls = _walls(mesh, grid, directions, solid)
    step, passable = directions[walls.direction], []
    for a in range(3):
        steps = np.ones([n - (k == a) for k, n in enumerate(grid.shape)], bool)
        for sign in (1, -1):
            steps[tuple((walls.cell - (np.eye(3, dtype=int)[a] if sign < 0 else 0))[(step == sign * np.eye(3, dtype=int)[a]).all(1)].T)] = False
        passable.append(steps)
    air = outer_region(~solid, passable)
    return ~air, walls[air[tuple(walls.cell.T)]]


def inside(mesh: TriMesh, grid: Grid) -> np.ndarray:
    """Cells whose centre is in the body, by a vote of the lines along the three axes."""
    votes = np.zeros(grid.shape, np.int8)
    for d in range(3):
        order = [(d + 1) % 3, (d + 2) % 3, d]
        hit = through_body(mesh, d, *(grid.centres[k] for k in order[:2]))
        switch = np.zeros([grid.shape[k] + (k == d) for k in order], np.int8)
        np.add.at(switch, (hit.i, hit.j, np.searchsorted(grid.centres[d], hit.depth)), hit.entering.astype(np.int8))
        votes += np.moveaxis(np.cumsum(switch, axis=2, dtype=np.int8)[..., :-1], (0, 1, 2), order)
    return votes >= 2


def _walls(mesh: TriMesh, grid: Grid, directions: np.ndarray, solid: np.ndarray) -> Walls:
    number = {tuple(c): i for i, c in enumerate(directions.tolist())}
    found = []
    for c in directions[[tuple(c) > (0, 0, 0) for c in directions.tolist()]]:
        cell, fraction, face = _steps(mesh, grid, c)
        for step, start, along in ((c, cell, fraction), (-c, cell + c, 1.0 - fraction)):
            found.append((number[tuple(step.tolist())], *_first(solid, step, start, along, face)))
    direction = np.repeat([f[0] for f in found], [len(f[1]) for f in found])
    cell, fraction, face = (np.concatenate(q) for q in list(zip(*found))[1:])
    start = grid.points(cell)
    step = grid.points(cell + directions[direction]) - start
    point = start + fraction[:, None] * step
    missed = face < 0
    if missed.any():
        face[missed] = cKDTree(mesh.vertices[mesh.faces].mean(1)).query(point[missed])[1]
    return Walls(cell, direction, fraction, face, point, normal_at(mesh, corner_normals(mesh), face, point))


def _steps(mesh: TriMesh, grid: Grid, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crossings along direction ``c``: the cell (H, 3) before each, fraction of the step, triangle."""
    d = int(np.flatnonzero(c)[0])
    e, f = (d + 1) % 3, (d + 2) % 3
    cell = lambda k, i, j: np.stack([{d: k, e: i, f: j}[axis] for axis in range(3)], axis=1)  # noqa: E731
    if np.count_nonzero(c) == 1:
        centre = np.concatenate([[-np.inf], grid.centres[d], [np.inf]])
        hit = crossings(mesh, d, grid.centres[e], grid.centres[f])
        k = np.searchsorted(grid.centres[d], hit.depth, side="right")
        with np.errstate(invalid="ignore"):                             # crossings outside the grid, dropped later
            fraction = (hit.depth - centre[k]) / (centre[k + 1] - centre[k])
        return cell(k - 1, hit.i, hit.j), fraction, hit.face
    h = grid.widths[0][0]
    if not all(np.allclose(w, h, rtol=1e-6, atol=0.0) for w in grid.widths):
        raise ValueError("diagonal steps need a grid of cubic cells")
    # In cell numbers, sheared along c, the diagonal lines through the centres stand on integers.
    x = (mesh.vertices - [q[0] for q in grid.centres]) / h
    sheared = np.stack([x[:, e] - c[e] * x[:, d], x[:, f] - c[f] * x[:, d], x[:, d]], axis=1)
    a, b = (np.arange(-max(c[q], 0) * (grid.shape[d] - 1), grid.shape[q] - min(c[q], 0) * (grid.shape[d] - 1)) for q in (e, f))
    hit = _crossings(sheared, mesh.faces, a, b)
    k = np.floor(hit.depth).astype(int)
    return cell(k, a[hit.i] + c[e] * k, b[hit.j] + c[f] * k), hit.depth - k, hit.face


def _first(solid: np.ndarray, step: np.ndarray, cell: np.ndarray, fraction: np.ndarray, face: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The crossing nearest to each fluid cell among those on its way along ``step``.

    A fluid cell whose neighbour is solid without a crossing between them, which happens where the
    mesh has a gap, gets one half-way, with face -1.
    """
    shape = np.array(solid.shape)
    within = ((cell >= 0) & (cell < shape) & (cell + step >= 0) & (cell + step < shape)).all(1)
    within[within] &= ~solid[tuple(cell[within].T)]
    at = np.ravel_multi_index(tuple(cell[within].T), solid.shape)
    order = np.lexsort((fraction[within], at))
    at, nearest = np.unique(at[order], return_index=True)
    keep = np.flatnonzero(within)[order[nearest]]

    here = tuple(slice(max(-s, 0), n - max(s, 0)) for s, n in zip(step, shape))
    there = tuple(slice(max(s, 0), n - max(-s, 0)) for s, n in zip(step, shape))
    entering = np.argwhere(~solid[here] & solid[there]) + np.maximum(-step, 0)
    missed = entering[~np.isin(np.ravel_multi_index(tuple(entering.T), solid.shape), at)]
    return (np.concatenate([cell[keep], missed]), np.concatenate([np.clip(fraction[keep], 0.0, 1.0), np.full(len(missed), 0.5)]),
            np.concatenate([face[keep], np.full(len(missed), -1)]))


def outer_region(fluid: np.ndarray, passable: list[np.ndarray]) -> np.ndarray:
    """The largest connected part of the fluid cells: the outer flow without closed cavities.

    ``passable[a]`` tells which steps between neighbours along axis ``a`` are open, one fewer than
    there are cells along it.
    """
    # On a grid of twice the density, even points stand for cells and odd ones for steps.
    free = np.zeros([2 * n - 1 for n in fluid.shape], bool)
    free[::2, ::2, ::2] = fluid
    free[1::2, ::2, ::2] = passable[0] & fluid[1:] & fluid[:-1]
    free[::2, 1::2, ::2] = passable[1] & fluid[:, 1:] & fluid[:, :-1]
    free[::2, ::2, 1::2] = passable[2] & fluid[:, :, 1:] & fluid[:, :, :-1]
    region = label(free)[0][::2, ::2, ::2]
    return fluid & (region == np.bincount(region[fluid]).argmax())


# --- the surface itself ---------------------------------------------------------------------------


def corner_normals(mesh: TriMesh) -> np.ndarray:
    """Unit normals (M, 3, 3) at the corners of every face, averaged over smooth surroundings.

    The faces around a vertex count by their angle there. An edge of more than 30 degrees stays an
    edge: faces across it are left out.
    """
    corner = mesh.vertices[mesh.faces]
    flat = _unit(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]))
    side = _unit(np.roll(corner, -1, axis=1) - corner)
    angle = np.arccos(np.clip(-(side * np.roll(side, 1, axis=1)).sum(-1), -1.0, 1.0)).ravel()

    vertex, face = mesh.faces.ravel(), np.repeat(np.arange(len(mesh.faces)), 3)
    order, count = np.argsort(vertex, kind="stable"), np.bincount(vertex)
    here, k = expand(count[vertex])
    there = order[(np.cumsum(count) - count)[vertex[here]] + k]         # every corner at the same vertex
    smooth = (flat[face[here]] * flat[face[there]]).sum(1) > _CREASE
    here, there = here[smooth], there[smooth]
    weighted = angle[there, None] * flat[face[there]]
    total = np.stack([np.bincount(here, w, minlength=len(vertex)) for w in weighted.T], axis=1)
    return _unit(total).reshape(-1, 3, 3)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def normal_at(mesh: TriMesh, normals: np.ndarray, face: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Normal at points on the given faces, interpolated between their ``corner_normals``."""
    corner = mesh.vertices[mesh.faces[face]]
    to = corner - point[:, None]
    whole = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    weight = np.stack([(np.cross(to[:, (m + 1) % 3], to[:, (m + 2) % 3]) * whole).sum(1) for m in range(3)], axis=1)
    return _unit((np.maximum(weight, 0.0)[..., None] * normals[face]).sum(1))


def is_mirrored(mesh: TriMesh, tolerance: float) -> bool:
    """Whether the body is its own mirror image in the plane y = 0, to within ``tolerance`` (m).

    Compares where lines on the two sides cross the surface, so it does not matter how the surface
    is cut into triangles.
    """
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    half = max(hi[1], -lo[1]) * (np.arange(40) + 0.5017) / 40.0
    y = np.concatenate([-half[::-1], half])
    for axis, other in ((0, 2), (2, 0)):
        lines = lo[other] + (hi[other] - lo[other]) * (np.arange(160) + 0.4983) / 160.0
        hit = _crossings(mesh.vertices[:, [1, other, axis]], mesh.faces, y, lines)
        at, size = hit.i * len(lines) + hit.j, len(y) * len(lines)
        count, total = (np.bincount(at, w, minlength=size).reshape(len(y), -1) for w in (None, hit.depth))
        differ = (count != count[::-1]) | (np.abs(total - total[::-1]) > tolerance * np.maximum(count, 1))
        if differ.sum() > _LEAK * np.count_nonzero(count):
            return False
    return True
