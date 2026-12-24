"""Cells of a Cartesian grid cut by a closed surface: what remains of them for the air.

A finite-volume scheme needs, for every cell, the open share of its six faces, its volume and the
area vector of the piece of wall in it. The first two are integrals of "inside the body or not"
along grid lines, which jump by a known amount where a line crosses a triangle, so each crossing
adds a term to them and nothing else has to be known about the triangles. Several lines per cell
are averaged. The wall follows from the faces: the area vectors of a closed cell add up to zero.
Hence a uniform flow stays uniform and no mass is lost at the wall, whatever the error of the
averages.

**Thin parts.** A fin thinner than a cell can leave air on both sides of itself in one cell. The
two sides must not mix, or the fin leaks. Only the larger one is kept; for the other the cell
counts as filled.

**Small cells.** A sliver between the wall and an open face hardly feels its other neighbours, and
its velocity oscillates. Cells less than half full therefore join the neighbour they are most open
to, and the two act as one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from ...geometry.model import TriMesh
from .voxel import Crossings, Grid, corner_normals, normal_at, nudged, outer_region, through_body

LINES = 4                   # through the inside of a cell, along either side of it
_FACE_LINES = 16            # across a face; the direction of the wall depends on these
_SMALLEST = 1e-4            # share of a cell below which it counts as filled
_CRUMB = 0.05               # the same beside a thin part, where the rest of a cell may be left of it and right
_JOINED = 0.5               # share of a cell below which it joins a neighbour
_FIT = 12                   # pieces of wall used to find its curvature
_SMOOTH = np.cos(np.radians(30.0))      # directions of the wall that differ by less belong to one smooth surface


@dataclass
class KeptSide:
    """Cells cut by a thin part, and the plane of the surface on the side of it that is kept."""

    cell: np.ndarray            # (S, 3)
    point: np.ndarray           # (S, 3) m
    normal: np.ndarray          # (S, 3)


@dataclass
class CutCells:
    """Geometry of the flow around the body on a grid of (nx, ny, nz) cells."""

    volume: np.ndarray          # share of each cell that is air, 0 for the cells left out
    open: list[np.ndarray]      # per axis: open share of the faces, one more than cells along it
    middle: list[np.ndarray]    # per axis: (3, ...) m, from the centre of the face to that of its open part
    offset: np.ndarray          # (3, nx, ny, nz) m, from the centre of the cell to that of its air, or of all the cells it has joined
    small: np.ndarray           # (K, 3) cells that have joined another one
    host: np.ndarray            # (K, 3) which one
    cell: np.ndarray            # (C, 3) cell each piece of wall belongs to, never a small one
    area: np.ndarray            # (C, 3) m^2, area vector of the wall, pointing into the body
    point: np.ndarray           # (C, 3) m, centre of the wall
    bending: np.ndarray         # (C, 3, 3) distance of the wall from the centre of the cell times grad n, n the outward normal
    kept: KeptSide              # cells of which only the part on one side of a thin part of the body is left

    def positions(self, grid: Grid, layers: int) -> np.ndarray:
        """Centres (3, ...) of the air in all cells and in ``layers`` of cells around the grid, which mirror them, m."""
        out = np.stack(np.meshgrid(*grid.centres, indexing="ij")) + self.offset
        out = np.pad(out, [(0, 0)] + [(layers, layers)] * 3, mode="symmetric")
        for d, e in enumerate(grid.edges):
            x = np.moveaxis(out[d], d, 0)
            last = len(x) - layers
            x[:layers], x[last:] = 2.0 * e[0] - x[:layers], 2.0 * e[-1] - x[last:]
        return out


def cut_cells(mesh: TriMesh, grid: Grid) -> CutCells:
    """Cuts a closed mesh out of a grid. Raises ``ValueError`` if the mesh is open or inside out."""
    mesh = nudged(mesh, grid)
    open_, middle = map(list, zip(*(_open_faces(mesh, grid, a) for a in range(3))))
    volume, offset, hits = _volumes(mesh, grid)
    split = _split_cells(grid, hits)
    if len(split.cell):
        _keep_one_side(split, grid, open_, middle, volume, offset)
        beside = np.zeros(grid.shape, bool)
        beside[tuple(hits.cell[hits.thin].T)] = True
        volume[binary_dilation(beside) & (volume < _CRUMB)] = 0.0
    _leave_out(volume, open_)

    faces = [np.multiply.outer(*(grid.widths[k] for k in range(3) if k != a)) for a in range(3)]
    area = np.stack([-np.diff(open_[a], axis=a) * np.expand_dims(faces[a], a) for a in range(3)])
    cell = np.argwhere((np.abs(area).sum(0) > 1e-6 * min(f.min() for f in faces)) & (volume > 0))
    point = _wall_points(grid, cell, area, hits, split)
    host = _hosts(volume, open_)
    small = np.flatnonzero(host != np.arange(host.size))
    _join(small, host, volume, open_, offset, grid)
    at = lambda flat: np.stack(np.unravel_index(flat, grid.shape), axis=1)  # noqa: E731
    owner = at(host[np.ravel_multi_index(tuple(cell.T), grid.shape)])
    area = area[(slice(None), *cell.T)].T
    centre = grid.points(owner) + offset[(slice(None), *owner.T)].T
    return CutCells(volume, open_, middle, offset, at(small), at(host[small]), owner, area, point, _bending(centre, area, point), split)


# --- shares of lines ------------------------------------------------------------------------------


def _inner(edges: np.ndarray, count: int) -> np.ndarray:
    """``count`` evenly spaced positions within every cell."""
    return (edges[:-1, None] + np.diff(edges)[:, None] * (np.arange(count) + 0.5) / count).ravel()


def _filled(hit: Crossings, i: np.ndarray, j: np.ndarray, shape: tuple[int, int], edges: np.ndarray, weight: float) -> tuple[np.ndarray, np.ndarray]:
    """Length share of the body along lines, summed with ``weight`` over the lines that belong to
    (i, j), and its first moment about the cell centre in units of the cell width."""
    k = np.searchsorted(edges, hit.depth, side="right") - 1
    whole = np.zeros((*shape, len(edges) + 1))
    np.add.at(whole, (i, j, np.minimum(k, len(edges) - 1) + 1), hit.entering * weight)
    whole = np.cumsum(whole, axis=2)[..., : len(edges) - 1]
    part, moment = np.zeros(whole.shape), np.zeros(whole.shape)
    within = (k >= 0) & (k < len(edges) - 1)
    i, j, k, sign = i[within], j[within], k[within], hit.entering[within] * weight
    rest = (edges[k + 1] - hit.depth[within]) / (edges[k + 1] - edges[k])           # of the cell beyond the crossing
    np.add.at(part, (i, j, k), sign * rest)
    np.add.at(moment, (i, j, k), sign * 0.5 * rest * (1.0 - rest))
    return whole + part, moment


def _open_faces(mesh: TriMesh, grid: Grid, a: int) -> tuple[np.ndarray, np.ndarray]:
    """Open share of the faces normal to axis ``a``, from lines in them along either axis, and the
    offset (3, ...) in m of its centre from that of the face."""
    filled, moment = 0.0, np.zeros((3, *(n + (k == a) for k, n in enumerate(grid.shape))))
    for d in (k for k in range(3) if k != a):
        other = 3 - a - d
        if (d + 1) % 3 == a:
            hit = through_body(mesh, d, grid.edges[a], _inner(grid.edges[other], _FACE_LINES))
            i, j, order = hit.i, hit.j // _FACE_LINES, (a, other, d)
        else:
            hit = through_body(mesh, d, _inner(grid.edges[other], _FACE_LINES), grid.edges[a])
            i, j, order = hit.i // _FACE_LINES, hit.j, (other, a, d)
        shape = tuple(grid.shape[k] + (k == a) for k in order[:2])
        share, first = _filled(hit, i, j, shape, grid.edges[d], 1.0 / _FACE_LINES)
        filled = filled + 0.5 * np.moveaxis(share, (0, 1, 2), order)
        moment[d] = np.moveaxis(first * grid.widths[d], (0, 1, 2), order)
    share = 1.0 - np.clip(filled, 0.0, 1.0)
    return share, _bounded(-moment / np.maximum(share, _SMALLEST), grid, a)


def _bounded(offset: np.ndarray, grid: Grid, skip: int | None = None) -> np.ndarray:
    """Keeps offsets (3, ...) within half a cell; the few lines through a sliver can disagree. In place."""
    for d in (k for k in range(3) if k != skip):
        half = 0.5 * grid.widths[d].reshape([-1 if k == d else 1 for k in range(3)])
        np.clip(offset[d], -half, half, out=offset[d])
    return offset


@dataclass
class _Hits:
    """Crossings of the lines through the interior of the cells, all three directions together."""

    cell: np.ndarray            # (H, 3)
    line: np.ndarray            # (H,) number that differs between lines, in ascending order
    axis: np.ndarray            # (H,)
    depth: np.ndarray           # (H,) m along the line, in ascending order on each line
    entering: np.ndarray        # (H,) +1 or -1
    thin: np.ndarray            # (H,) whether the body ends again within two cells behind this surface
    point: np.ndarray           # (H, 3) m
    normal: np.ndarray          # (H, 3) out of the body
    area: np.ndarray            # (H,) m^2, share of the surface a crossing stands for


def _volumes(mesh: TriMesh, grid: Grid) -> tuple[np.ndarray, np.ndarray, _Hits]:
    volume, offset, found, first = np.zeros(grid.shape), np.zeros((3, *grid.shape)), [], 0
    normals = corner_normals(mesh)
    for d in range(3):
        order = ((d + 1) % 3, (d + 2) % 3, d)
        a, b = (_inner(grid.edges[k], LINES) for k in order[:2])
        hit = through_body(mesh, d, a, b)
        filled, moment = _filled(hit, hit.i // LINES, hit.j // LINES, tuple(grid.shape[k] for k in order[:2]), grid.edges[d], LINES**-2)
        volume += np.moveaxis(filled, (0, 1, 2), order) / 3.0
        offset[d] = -np.moveaxis(moment * grid.widths[d], (0, 1, 2), order)

        line = hit.i * len(b) + hit.j
        k = np.searchsorted(grid.edges[d], hit.depth, side="right") - 1
        cell, point = np.empty((len(k), 3), int), np.empty((len(k), 3))
        for axis, c, p in zip(order, (hit.i // LINES, hit.j // LINES, k), (a[hit.i], b[hit.j], hit.depth)):
            cell[:, axis], point[:, axis] = c, p
        normal = normal_at(mesh, normals, hit.face, point)
        behind = np.prod([grid.widths[axis][cell[:, axis]] for axis in order[:2]], axis=0) / LINES**2
        thin = _thin(line, hit.entering, hit.depth, normal, d, grid.widths[d][np.clip(k, 0, grid.shape[d] - 1)])
        hits = _Hits(cell, first + line, np.full(len(k), d), hit.depth, hit.entering, thin, point, normal, np.abs(normal[:, d]) * behind)
        found.append(_Hits(*(q[(k >= 0) & (k < grid.shape[d])] for q in vars(hits).values())))
        first += len(a) * len(b)
    volume = 1.0 - np.clip(volume, 0.0, 1.0)
    hits = _Hits(*(np.concatenate(q) for q in zip(*(vars(f).values() for f in found))))
    return volume, _bounded(offset / np.maximum(volume, _SMALLEST), grid), hits


def _thin(line: np.ndarray, entering: np.ndarray, depth: np.ndarray, normal: np.ndarray, d: int, width: np.ndarray) -> np.ndarray:
    """Crossings whose line meets a nearly parallel surface at the other end of its way through the body."""
    out = np.zeros(len(line), bool)
    start = np.flatnonzero((line[1:] == line[:-1]) & (entering[:-1] == 1) & (entering[1:] == -1))
    opposed = -(normal[start] * normal[start + 1]).sum(1) > 0.9
    near = (depth[start + 1] - depth[start]) * np.abs(normal[start, d]) < 2.0 * width[start]
    out[start], out[start + 1] = opposed & near, opposed & near
    return out


# --- cells beside a thin part ---------------------------------------------------------------------


def _split_cells(grid: Grid, hits: _Hits) -> KeptSide:
    """Cells of which a thin part may cut off a piece on its far side."""
    flat = np.ravel_multi_index(tuple(hits.cell.T), grid.shape)
    cells, owner = np.unique(flat, return_inverse=True)
    cell = np.stack(np.unravel_index(cells, grid.shape), axis=1)
    total = lambda q: np.stack([np.bincount(owner, q[:, k], len(cells)) for k in range(q.shape[1])], axis=1)  # noqa: E731
    weighted = hits.area[:, None] * hits.normal
    spread = total((weighted[:, :, None] * hits.normal[:, None]).reshape(-1, 9)).reshape(-1, 3, 3)
    main = np.linalg.eigh(spread)[1][:, :, 2]                           # direction most of the normals lie along
    facing = (hits.normal * main[owner]).sum(1)
    sides, areas, thin = [], [], []
    for sign in (1.0, -1.0):
        mine = (hits.area * (sign * facing > 0.5))[:, None]
        area = np.maximum(total(mine), 1e-300)
        normal = total(mine * hits.normal) / area
        sides.append(KeptSide(cell, total(mine * hits.point) / area, normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)))
        areas.append(area[:, 0])
        thin.append(total(mine * hits.thin[:, None])[:, 0] > 0.5 * area[:, 0])
    one, two = sides
    both = (np.minimum(*areas) > 1e-3 * np.maximum(*areas)) & (((one.point - two.point) * main).sum(1) > 0)     # and the body between them
    first = np.where(both, _half_volume(one, grid)[0] >= _half_volume(two, grid)[0], areas[0] > areas[1])
    pick = lambda a, b: np.where(first.reshape(-1, *[1] * (a.ndim - 1)), a, b)  # noqa: E731
    kept = KeptSide(cell, pick(one.point, two.point), pick(one.normal, two.normal))
    # At the edge of a part its two sides are connected through the rest of the cell.
    apart = _filled_share(KeptSide(cell, 0.5 * (one.point + two.point), kept.normal), grid, hits) > 0.5
    chosen = np.where(both, apart, pick(*thin))
    return KeptSide(kept.cell[chosen], kept.point[chosen], kept.normal[chosen])


def _filled_share(plane: KeptSide, grid: Grid, hits: _Hits) -> np.ndarray:
    """Share (S,) of a plane through each cell that lies in the body.

    Less than all of it means that the air on its two sides is connected around the edge of a part.
    """
    span = 1.001 * max(e[-1] - e[0] for e in grid.edges)
    key = hits.line * span + hits.depth - np.array([e[0] for e in grid.edges])[hits.axis]      # ascending
    within, filled, first = 0.0, 0.0, 0
    s = np.arange(LINES)
    for d in range(3):
        e, f = (d + 1) % 3, (d + 2) % 3
        i, j = (plane.cell[:, k, None] * LINES + s for k in (e, f))
        i, j = np.broadcast_arrays(i[:, :, None], j[:, None, :])
        at = {e: _inner(grid.edges[e], LINES)[i], f: _inner(grid.edges[f], LINES)[j]}
        lo, hi = _interval(plane, grid, d, at)
        inside = (hi - lo > 0.0) & (hi - lo < 1.0)                      # the plane meets the line in the cell
        where = np.where(lo > 0.0, lo, hi)
        depth = where * grid.widths[d][plane.cell[:, d]][:, None, None] + grid.edges[d][plane.cell[:, d]][:, None, None] - grid.edges[d][0]
        line = first + i * grid.shape[f] * LINES + j
        before = np.searchsorted(key, line * span + depth) - 1
        behind = (before >= 0) & (hits.line[before] == line)
        next_ = np.minimum(before + 1, len(key) - 1)
        ahead = ~behind & (hits.line[next_] == line)
        solid = np.where(behind, hits.entering[before] > 0, ahead & (hits.entering[next_] < 0))
        weight = np.abs(plane.normal[:, d]) * grid.widths[e][plane.cell[:, e]] * grid.widths[f][plane.cell[:, f]]
        within = within + weight * inside.sum((1, 2))
        filled = filled + weight * (inside & solid).sum((1, 2))
        first += grid.shape[e] * grid.shape[f] * LINES**2
    return filled / np.maximum(within, 1e-300)


def _interval(split: KeptSide, grid: Grid, axis: int, fixed: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Start and end, in cell widths, of the part of a line along ``axis`` on the kept side.

    ``fixed`` holds the coordinates (S, ...) of the line on the other two axes.
    """
    low = grid.edges[axis][split.cell[:, axis]]
    width = grid.widths[axis][split.cell[:, axis]]
    grow = lambda q: q.reshape(-1, *[1] * (next(iter(fixed.values())).ndim - 1))  # noqa: E731
    height = grow((low - split.point[:, axis]) * split.normal[:, axis])
    height = height + sum((x - grow(split.point[:, k])) * grow(split.normal[:, k]) for k, x in fixed.items())
    slope = grow(split.normal[:, axis] * width)
    slope = np.where(np.abs(slope) < 1e-12 * grow(width), 1e-12 * grow(width), slope)
    root = np.clip(-height / slope, 0.0, 1.0)
    return np.where(slope > 0, root, 0.0), np.where(slope > 0, 1.0, root)


def _half_volume(split: KeptSide, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Share (S,) of the cell on the kept side and the offset (S, 3) of its centre, m."""
    s = (np.arange(2 * LINES) + 0.5) / (2 * LINES)
    share, offset = [], []
    for d in range(3):
        e, f = (k for k in range(3) if k != d)
        at = lambda k, q: (grid.edges[k][split.cell[:, k]][:, None] + grid.widths[k][split.cell[:, k]][:, None] * q)  # noqa: E731
        lo, hi = _interval(split, grid, d, {e: at(e, s)[:, :, None], f: at(f, s)[:, None, :]})
        share.append((hi - lo).mean((1, 2)))
        offset.append((0.5 * (hi**2 - lo**2)).mean((1, 2)) / np.maximum(share[-1], 1e-9) - 0.5)
    widths = np.stack([grid.widths[k][split.cell[:, k]] for k in range(3)], axis=1)
    return np.mean(share, axis=0), np.stack(offset, axis=1) * widths


def _keep_one_side(split: KeptSide, grid: Grid, open_: list[np.ndarray], middle: list[np.ndarray], volume: np.ndarray, offset: np.ndarray) -> None:
    """Closes the faces of split cells beyond the thin part, in place."""
    index = tuple(split.cell.T)
    half, away = _half_volume(split, grid)
    offset[(slice(None), *index)] = np.where(half < 0.98 * volume[index], away.T, offset[(slice(None), *index)])
    volume[index] = np.minimum(volume[index], half)
    number = np.full(grid.shape, -1)
    number[index] = np.arange(len(split.cell))
    s = (np.arange(2 * LINES) + 0.5) / (2 * LINES)
    for a in range(3):
        padded = np.moveaxis(np.pad(number, [(int(k == a),) * 2 for k in range(3)], constant_values=-1), a, 0)
        rows = [np.moveaxis(q, 0, a) for q in (padded[:-1], padded[1:])]                       # of the cells before and after each face
        face = np.argwhere((rows[0] >= 0) | (rows[1] >= 0))
        rows = [q[tuple(face.T)] for q in rows]
        share, away = 0.0, np.zeros((3, len(face)))
        for d in (k for k in range(3) if k != a):
            other = 3 - a - d
            fixed = {a: np.broadcast_to(grid.edges[a][face[:, a]][:, None], (len(face), len(s))),
                     other: grid.edges[other][face[:, other]][:, None] + grid.widths[other][face[:, other]][:, None] * s}
            lo, hi = 0.0, 1.0
            for row in rows:
                start, end = _interval(KeptSide(face, split.point[row], split.normal[row]), grid, d, fixed)
                lo, hi = np.maximum(lo, np.where(row[:, None] >= 0, start, 0.0)), np.minimum(hi, np.where(row[:, None] >= 0, end, 1.0))
            length = np.maximum(hi - lo, 0.0)
            share = share + 0.5 * length.mean(1)
            away[d] = ((length * (0.5 * (hi + lo) - 0.5)).mean(1) / np.maximum(length.mean(1), 1e-9)) * grid.widths[d][face[:, d]]
        for k, (row, neighbour) in enumerate(zip(rows, rows[::-1])):
            # A whole cell on the far side may have a corner on this one that no line has noticed.
            cell = np.clip(face - (1 - k) * np.eye(3, dtype=int)[a], 0, np.array(grid.shape) - 1)
            height = ((grid.points(cell) - split.point[neighbour]) * split.normal[neighbour]).sum(1)
            smallest = np.min([grid.widths[d][cell[:, d]] for d in range(3)], axis=0)
            share = np.where((row < 0) & (height < -0.5 * smallest), 0.0, share)
        at = tuple(face.T)
        middle[a][(slice(None), *at)] = np.where(share < 0.98 * open_[a][at], away, middle[a][(slice(None), *at)])
        open_[a][at] = np.minimum(open_[a][at], share)


def _leave_out(volume: np.ndarray, open_: list[np.ndarray]) -> None:
    """Fills closed cavities and cells that are too small and closes their faces, in place."""
    air = volume >= _SMALLEST
    volume[~outer_region(air, [np.take(open_[a], range(1, volume.shape[a]), a) > 0 for a in range(3)])] = 0.0
    for a in range(3):
        n = volume.shape[a]
        used = np.pad(volume > 0, [(int(k == a),) * 2 for k in range(3)], constant_values=True)
        open_[a] *= np.take(used, range(n + 1), a) & np.take(used, range(1, n + 2), a)


def _neighbours(shape: tuple[int, int, int]) -> list[int]:
    """Distance in flat index to the neighbour along each axis."""
    return [int(np.prod(shape[a + 1 :])) for a in range(3)]


def _hosts(volume: np.ndarray, open_: list[np.ndarray]) -> np.ndarray:
    """Flat index of the cell that every cell acts as one with, by default itself."""
    shape = volume.shape
    small = np.argwhere((volume > 0) & (volume < _JOINED))
    flat = np.ravel_multi_index(tuple(small.T), shape)
    best, choice = np.zeros(len(small)), flat.copy()
    for a, stride in enumerate(_neighbours(shape)):
        for side in (0, 1):
            face = small + side * np.eye(3, dtype=int)[a]
            within = (face[:, a] > 0) & (face[:, a] < shape[a])
            other = np.where(within, flat + (2 * side - 1) * stride, flat)
            fuller = volume.ravel()[other] > volume.ravel()[flat]       # which rules out circles
            share = open_[a][tuple(face.T)] * within * fuller
            better = share > best + 1e-3                                # so that mirror images make the same choice
            best, choice = np.where(better, share, best), np.where(better, other, choice)
    host = np.arange(volume.size)
    host[flat] = choice
    while (host[host] != host).any():
        host = host[host]
    return host


def _join(small: np.ndarray, host: np.ndarray, volume: np.ndarray, open_: list[np.ndarray], offset: np.ndarray, grid: Grid) -> None:
    """Closes the faces between joined cells and moves their centres to the common one, in place."""
    for a in range(3):
        inner = tuple(slice(1, -1) if k == a else slice(None) for k in range(3))
        together = host.reshape(volume.shape)
        before, after = (np.take(together, r, a) for r in (range(volume.shape[a] - 1), range(1, volume.shape[a])))
        open_[a][inner] *= before != after
    group = np.concatenate([small, np.unique(host[small])])
    place = np.stack(np.unravel_index(group, volume.shape), axis=1)
    owner, own = host[group], grid.points(place)
    air = volume.ravel()[group] * np.prod([grid.widths[d][place[:, d]] for d in range(3)], axis=0)
    centre = own + offset.reshape(3, -1)[:, group].T
    total = np.bincount(owner, air, volume.size)[owner]
    for d in range(3):
        offset[d].ravel()[group] = np.bincount(owner, air * centre[:, d], volume.size)[owner] / total - own[:, d]


def _wall_points(grid: Grid, cell: np.ndarray, area: np.ndarray, hits: _Hits, split: KeptSide) -> np.ndarray:
    """Mean position of the surface in each cell; on the closed faces where there is none."""
    size = int(np.prod(grid.shape))
    flat = np.ravel_multi_index(tuple(hits.cell.T), grid.shape)
    total = np.bincount(flat, hits.area, size)
    mean = np.stack([np.bincount(flat, hits.area * hits.point[:, k], size) for k in range(3)], axis=1) / np.maximum(total, 1e-300)[:, None]
    at_split = np.ravel_multi_index(tuple(split.cell.T), grid.shape)
    mean[at_split], total[at_split] = split.point, 1.0
    flat = np.ravel_multi_index(tuple(cell.T), grid.shape)
    toward = area[(slice(None), *cell.T)].T
    toward = toward / np.abs(toward).max(1, keepdims=True)
    closed = grid.points(cell) + 0.5 * toward * np.stack([grid.widths[k][cell[:, k]] for k in range(3)], axis=1)
    return np.where(total[flat][:, None] > 0, mean[flat], closed)


def _bending(centre: np.ndarray, area: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Curvature of the wall from a linear fit of its direction over the nearest pieces of it.

    Pieces beyond an edge, whose direction differs by more than 30 degrees, are left out.
    """
    normal = -area / np.linalg.norm(area, axis=1, keepdims=True)
    near = cKDTree(point).query(point, k=min(_FIT, len(point)))[1]
    to = point[near] - point[:, None]
    turn = normal[near] - normal[:, None]
    weight = (normal[near] * normal[:, None]).sum(-1) > _SMOOTH
    left = np.einsum("nk,nki,nkj->nij", weight, to, to)
    right = np.einsum("nk,nki,nkj->nij", weight, to, turn)
    trace = np.trace(left, axis1=1, axis2=2)[:, None, None]
    gradient = np.linalg.solve(left + (1e-2 * trace + 1e-300) * np.eye(3), right)
    distance = np.maximum(((centre - point) * normal).sum(1), 0.0)
    return distance[:, None, None] * gradient
