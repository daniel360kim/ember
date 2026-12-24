r"""Steady compressible inviscid flow around a body that cuts a Cartesian grid.

The Euler equations are integrated over the part of every cell outside the body,

    V dU/dt = - sum_faces A F(U) - A_wall (0, p, 0),     U = (rho, rho u, rho E),

with second-order reconstruction of the primitive variables and the HLLC approximate Riemann solver
(Toro, Spruce & Speares, Shock Waves 4, 1994) at every face. In a subsonic stream the jump of the
normal velocity in the Riemann problem is scaled with the Mach number (Rieper, J. Comput. Phys. 230,
2011), without which upwind schemes smear slow flow. The wall only exerts pressure, so mass and energy
are conserved to rounding and the force on the body is exactly the momentum the air loses. This is the
approach of Aftosmis, Berger & Melton (AIAA J. 36, 1998).

**Steady state.** Each cell advances with its own time step. The steps are the smoother of a
multigrid cycle (full approximation storage; Jameson, Appl. Math. Comput. 13, 1983). Coarser grids
cut the same body and use the first-order scheme.

Units: lengths in metres; density and speed of sound of the free stream are one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ...core.constants import GAMMA_AIR as GAMMA
from ...geometry.model import TriMesh
from .cutcell import CutCells, cut_cells
from .potential import potential_flow
from .voxel import Grid
from .wallfit import WallFit, fit_at_walls

GHOST = 2                       # layers of cells outside the domain on every side
_BLOCK, _BLOCK_GPU = 16_000, 1_000_000          # cells worked on at a time, to stay in the cache of a CPU and to save memory on a GPU
_FLOOR = 1e-3                   # smallest density and pressure
_SMOOTH = 0.1                   # change from cell to cell, over that of the whole flow, up to which no limiter is wanted
_FASTEST = 1.2                  # speed in the first guess for a subsonic flow
_START = 5                      # cycles on each coarser grid before the finest one in a supersonic flow
_SWEEPS = 2                     # time steps on each coarser grid in a cycle
_STAGES = {True: ((0.5, 1.0), 0.8), False: ((0.1481, 0.4, 1.0), 1.3)}    # Runge-Kutta stages and CFL number, second and first order


def freestream(mach: float, flow: np.ndarray) -> np.ndarray:
    """Primitive variables (density, velocity, pressure) of the undisturbed air moving along ``flow``."""
    return np.array([1.0, *(mach * np.asarray(flow, float)), 1.0 / GAMMA])


def hllc(left: Tensor, right: Tensor, axis: int, slowest: float = 1.0) -> Tensor:
    """Flux of (rho, rho u, rho E) along ``axis`` between two primitive states (5, ...).

    The jump in normal velocity is scaled with the local Mach number, taken between ``slowest`` and
    one, so 1 gives the original scheme. Written without ``torch.where``, which costs as much as
    twenty multiplications on a CPU.
    """
    t1, t2 = 1 + (axis + 1) % 3, 1 + (axis + 2) % 3
    rl, ul, pl, rr, ur, pr = left[0], left[1 + axis], left[4], right[0], right[1 + axis], right[4]
    aal, aar = GAMMA * pl / rl, GAMMA * pr / rr
    al, ar = aal.sqrt(), aar.sqrt()
    if slowest < 1.0:
        speed_l = (ul * ul).addcmul_(left[t1], left[t1]).addcmul_(left[t2], left[t2])
        speed_r = (ur * ur).addcmul_(right[t1], right[t1]).addcmul_(right[t2], right[t2])
        mach = torch.maximum(speed_l / aal, speed_r / aar).clamp_(slowest**2, 1.0).sqrt_()
        mean, half = 0.5 * (ul + ur), (ul - ur).mul_(mach).mul_(0.5)
        ul, ur = mean + half, mean - half

    sl, sr = torch.minimum(ul - al, ur - ar), torch.maximum(ul + al, ur + ar)
    ml, mr = rl * (sl - ul), rr * (sr - ur)
    s = (pr - pl).addcmul_(ml, ul).addcmul_(mr, ur, value=-1.0).div_(ml - mr)       # speed of the contact
    side = torch.sign(s + 1e-30).add_(1.0).mul_(0.5)                                # 1 if the face lies left of it
    r, u, v1, v2, p, m, sk = (
        torch.lerp(b, a, side) for a, b in ((rl, rr), (ul, ur), (left[t1], right[t1]), (left[t2], right[t2]), (pl, pr), (ml, mr), (sl, sr)))
    wave = torch.lerp(sr.clamp_min(0.0), sl.clamp_max(0.0), side)
    e = (u * u).addcmul_(v1, v1).addcmul_(v2, v2).mul_(r).mul_(0.5).add_(p, alpha=1.0 / (GAMMA - 1.0))
    rs, ru = m / (sk - s), r * u                                                    # density between the waves
    es = (s + p / m).mul_(s - u).add_(e / r).mul_(rs)
    flux = torch.empty_like(left)
    flux[0] = mass = torch.addcmul(ru, wave, rs - r)
    flux[1 + axis] = torch.addcmul(p, ru, u).addcmul_(wave, (rs * s).sub_(ru))
    flux[t1], flux[t2] = mass * v1, mass * v2
    flux[4] = ((e + p) * u).addcmul_(wave, es - e)
    return flux


def limited(a: Tensor, b: Tensor, smooth: Tensor | float = 0.0) -> Tensor:
    """Mean of two slopes that tends to the smaller one where they differ much, as in a shock, and is zero
    where they disagree in sign (van Albada, van Leer & Roberts, Astron. Astrophys. 108, 1982).

    Slopes whose square is below ``smooth`` are simply averaged, so that the extrema of a smooth flow
    are not cut off.
    """
    return (a * b).add_(smooth).clamp_min_(0.0).mul_(a + b).div_((a * a).addcmul_(b, b).add_(2.0 * smooth + 1e-30))


def conserved(w: Tensor) -> Tensor:
    kinetic = 0.5 * w[0] * (w[1] * w[1] + w[2] * w[2] + w[3] * w[3])
    return torch.cat([w[:1], w[:1] * w[1:4], (w[4] / (GAMMA - 1.0) + kinetic)[None]])


def primitive(u: Tensor) -> Tensor:
    r = u[0].clamp_min(_FLOOR)
    v = u[1:4] / r
    p = (GAMMA - 1.0) * (u[4] - 0.5 * r * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
    return torch.cat([r[None], v, p.clamp_min_(_FLOOR)[None]])


@dataclass
class _Slopes:
    """What second-order reconstruction needs in a slab. Tensors broadcast to its shape."""

    inverse_gap: Tensor         # between the centres of neighbouring cells, two more than faces, 1/m
    ahead: Tensor               # from the centre of the cell below a face to the face, m
    behind: Tensor              # and of the cell above it, negative
    smooth: Tensor              # (5, ...) square of the slopes that need no limiter, one more than faces
    lower: tuple[Tensor, Tensor]    # faces, counted through the slab, whose cell below is at the wall; their columns in WallFit.states
    upper: tuple[Tensor, Tensor]    # the same for the cell above


@dataclass
class _Slab:
    """The part of the faces along ``axis`` that is worked on at a time."""

    axis: int
    cut: int                    # axis across which the grid is cut into slabs
    start: int
    size: int
    open: Tensor                # open share of the faces
    slopes: _Slopes | None


class EulerLevel:
    """The discrete equations on one grid. States of the cells are (5, nx, ny, nz).

    ``point`` and ``area`` (C, 3) are the pieces of wall: their centres and their area vectors, which
    point into the body.
    """

    def __init__(self, grid: Grid, cut: CutCells, free: np.ndarray, *, symmetric: bool, second_order: bool, device, dtype):
        self.grid, self.shape, self.symmetric, self.second_order = grid, grid.shape, symmetric, second_order
        self._as = dict(device=torch.device(device), dtype=dtype)
        self._mach = float(np.linalg.norm(free[1:4]))
        self.air, self.point, self.area = cut.volume > 0, cut.point, cut.area
        self.free, self.volume, self.fluid = self.tensor(free), self.tensor(cut.volume), self.tensor(self.air)
        self._inverse_width = [self.tensor(self._along(1.0 / w, d)) for d, w in enumerate(grid.widths)]
        self._set_joined(cut)
        self._set_walls(cut)
        self._set_reach(cut)
        self._fit, slopes = self._set_reconstruction(cut) if second_order else (None, None)
        self._slabs = [s for d in range(3) for s in self._make_slabs(cut, d, slopes)]
        self._w = self.free.reshape(5, 1, 1, 1).repeat(1, *(n + 2 * GHOST for n in self.shape))

    # -- set-up --------------------------------------------------------------------------------

    def tensor(self, a: np.ndarray) -> Tensor:
        return torch.as_tensor(np.asarray(a, float), **self._as)

    def _index(self, a: np.ndarray) -> Tensor:
        return torch.as_tensor(np.asarray(a, np.int64), device=self._as["device"])

    @staticmethod
    def _along(q: np.ndarray, d: int) -> np.ndarray:
        """Values along axis ``d``, shaped to broadcast over the other two."""
        return q.reshape([-1 if k == d else 1 for k in range(3)])

    def _set_joined(self, cut: CutCells) -> None:
        small, host = (np.ravel_multi_index(tuple(c.T), self.shape) for c in (cut.small, cut.host))
        size = np.multiply.outer(np.multiply.outer(*self.grid.widths[:2]), self.grid.widths[2]).ravel()
        self.small, self.host, self._size_ratio = self._index(small), self._index(host), self.tensor(size[small] / size[host])
        # Rates are per volume of the host. This shares the inflow of joined cells out among them by the air in them.
        air, portion = cut.volume.ravel() * size, np.ones(size.size)
        total = air + np.bincount(host, air[small], size.size)
        portion[host] = air[host] / total[host]
        portion[small] = air[small] / total[host] * size[host] / size[small]
        self.portion = self.tensor(portion.reshape(self.shape))

    def _set_walls(self, cut: CutCells) -> None:
        size = np.prod([self.grid.widths[d][cut.cell[:, d]] for d in range(3)], axis=0)
        area = np.linalg.norm(cut.area, axis=1)
        self._wall_cell = self._index(np.ravel_multi_index(tuple(cut.cell.T), self.shape))
        self._into_wall, self._wall_share = self.tensor((cut.area / area[:, None]).T), self.tensor(area / size)
        self._bending = self.tensor(cut.bending if self.second_order else np.zeros((len(area), 3, 3)))
        passes = 0.0                                                    # open share of the cell in the direction of the wall
        for d in range(3):
            face = cut.cell + np.eye(3, dtype=int)[d] * (cut.area[:, [d]] > 0)
            passes = passes + (cut.area[:, d] / area) ** 2 * cut.open[d][tuple(face.T)]
        self._closed = self.tensor((1.0 - passes) ** 2)

    def _set_reach(self, cut: CutCells) -> None:
        """What limits the time step: open faces and walls per volume, 1/m. Joined cells have those of all."""
        self._wall_reach = torch.zeros(self.shape, **self._as)
        self._wall_reach.view(-1).index_add_(0, self._wall_cell, self._wall_share)
        self._reach = []
        for d, (share, n) in enumerate(zip(cut.open, self.shape)):
            reach = self.tensor(np.maximum(np.take(share, range(n), d), np.take(share, range(1, n + 1), d))) * self._inverse_width[d]
            self._reach.append(self._gathered(reach[None])[0])

    def _set_reconstruction(self, cut: CutCells) -> tuple[WallFit, list[dict]]:
        """The fit beside walls and, for every axis, the arrays of :class:`_Slopes` for all faces."""
        # The faster the flow, the more of its steep changes are shocks.
        scale = max(0.0, 1.0 - self._mach**2) * np.array([0.5 * self._mach**2, *[self._mach] * 3, 0.5 * self._mach**2])
        positions, out = cut.positions(self.grid, GHOST), []
        for d, n in enumerate(self.shape):
            x = positions[d][tuple(slice(None) if k == d else slice(GHOST, -GHOST) for k in range(3))]
            gap = np.diff(x, axis=d)
            edges = self._along(self.grid.edges[d], d)
            width = np.pad(self.grid.widths[d], 1, mode="edge")
            out.append(dict(
                inverse_gap=np.divide(1.0, gap, out=np.zeros_like(gap), where=gap > 0.0),      # cells joined into one have the same centre
                ahead=edges - np.take(x, range(GHOST - 1, GHOST + n), d), behind=edges - np.take(x, range(GHOST, GHOST + n + 1), d),
                smooth=((_SMOOTH * scale[:, None] / width) ** 2).reshape(5, *self._along(width, d).shape)))
        return fit_at_walls(self.grid, cut, positions, GHOST, _SMOOTH * scale, self.tensor, self._index), out

    def _make_slabs(self, cut: CutCells, d: int, slopes: list[dict] | None) -> list[_Slab]:
        across = 1 if d == 0 else 0
        whole, block = self.shape[across], _BLOCK if self._as["device"].type == "cpu" else _BLOCK_GPU
        thick = max(1, block * whole // int(np.prod(self.shape)))
        slabs = []
        for start in range(0, whole, thick):
            size = min(thick, whole - start)
            part = lambda a: self.tensor(np.take(a, range(start, start + size), across))  # noqa: B023, E731  used at once
            chosen = None
            if slopes is not None:
                sides = [self._wall_faces(d, upper, across, start, cut.open[d].shape, size) for upper in (True, False)]
                chosen = _Slopes(*(part(slopes[d][k]) for k in ("inverse_gap", "ahead", "behind")), self.tensor(slopes[d]["smooth"]), *sides)
            slabs.append(_Slab(d, across, start, size, part(cut.open[d]), chosen))
        return slabs

    def _wall_faces(self, d: int, upper: bool, across: int, start: int, shape: tuple[int, ...], size: int) -> tuple[Tensor, Tensor]:
        """Faces of a slab that are the upper or lower ones of cells at the wall, and their columns in the fit."""
        fit, first = self._fit, start * np.eye(3, dtype=int)[across]
        column = np.flatnonzero((fit.axis == d) & (fit.upper == upper) & (fit.face[:, across] >= start) & (fit.face[:, across] < start + size))
        shape = tuple(size if k == across else n for k, n in enumerate(shape))
        return self._index(np.ravel_multi_index(tuple((fit.face[column] - first).T), shape)), self._index(column)

    # -- cells that act as one -----------------------------------------------------------------

    def joined(self, field: Tensor) -> Tensor:
        """Copies the values of (n, nx, ny, nz) in the hosts to the small cells joined to them, in place."""
        flat = field.reshape(len(field), -1)
        flat[:, self.small] = flat[:, self.host]
        return field

    def _gathered(self, rate: Tensor) -> Tensor:
        """Adds rates per volume (n, nx, ny, nz) of small cells to those of their hosts, in place."""
        flat = rate.reshape(len(rate), -1)
        flat.index_add_(1, self.host, flat[:, self.small] * self._size_ratio)
        return rate

    # -- equations -----------------------------------------------------------------------------

    def primitive(self, u: Tensor) -> Tensor:
        """Primitive variables including the ghost layers. The memory is reused by the next call."""
        g, w = GHOST, self._w
        w[:, g:-g, g:-g, g:-g] = primitive(u)
        if self.symmetric:
            w[:, :, :g] = w[:, :, g : 2 * g].flip(2) * w.new_tensor([1.0, 1.0, -1.0, 1.0, 1.0]).reshape(5, 1, 1, 1)
        return w

    def time_step(self, w: Tensor, cfl: float) -> Tensor:
        """Local time step over the open share of the cell, zero in the body.

        A cell with volume share k and time step k dt changes by dt times :meth:`rate`, so the
        limit depends on its open faces only.
        """
        w = w[:, GHOST:-GHOST, GHOST:-GHOST, GHOST:-GHOST]
        a = torch.sqrt(GAMMA * w[4] / w[0])
        waves = sum((w[1 + d].abs() + a) * self._reach[d] for d in range(3)) + a * self._wall_reach
        return self.joined((cfl * self.fluid / waves.clamp_min(1e-20))[None])[0]

    def rate(self, w: Tensor) -> Tensor:
        """Net inflow of (rho, rho u, rho E) into every cell per unit of its full volume."""
        out = torch.zeros(5, *self.shape, **self._as)
        beside = self._fit.states(w) if self._fit is not None else None
        for s in self._slabs:
            self._sweep(w, s, beside, out)
        out.reshape(5, -1)[1:4].index_add_(1, self._wall_cell, -self._pressure_on_wall(w, beside) * self._wall_share * self._into_wall)
        return self.joined(self._gathered(out))

    def _sweep(self, w: Tensor, s: _Slab, beside: Tensor | None, out: Tensor) -> None:
        """Adds the fluxes through the faces of a slab to ``out``."""
        d, n = s.axis + 1, self.shape[s.axis]
        for k in range(3):
            if k != s.axis:
                w = w.narrow(k + 1, GHOST + (s.start if k == s.cut else 0), s.size if k == s.cut else self.shape[k])
        left, right = w.narrow(d, 1, n + 1), w.narrow(d, 2, n + 1)
        if s.slopes is not None:
            jump = torch.diff(w, dim=d).mul_(s.slopes.inverse_gap)
            slope = limited(jump.narrow(d, 0, n + 2), jump.narrow(d, 1, n + 2), s.slopes.smooth)
            left = torch.addcmul(left, slope.narrow(d, 0, n + 1), s.slopes.ahead)
            right = torch.addcmul(right, slope.narrow(d, 1, n + 1), s.slopes.behind)
            for state, (face, column) in ((left, s.slopes.lower), (right, s.slopes.upper)):
                state.view(5, -1)[:, face] = beside[:, column]
                for k in (0, 4):
                    state[k].clamp_min_(_FLOOR)
        slowest = min(self._mach, 1.0) if self.second_order else 1.0
        flux = hllc(left, right, s.axis, slowest).mul_(s.open)
        out.narrow(s.cut + 1, s.start, s.size).sub_(torch.diff(flux, dim=d).mul_(self._inverse_width[s.axis]))

    def wall_pressure(self, w: Tensor) -> Tensor:
        """Static pressure (C,) on every piece of wall, from the primitive variables with ghosts."""
        return self._pressure_on_wall(w, self._fit.states(w) if self._fit is not None else None)

    def _pressure_on_wall(self, w: Tensor, beside: Tensor | None) -> Tensor:
        """The pressure on the wall differs from that in the cell for two reasons.

        Over the short distance d between them it takes d rho u.(grad n).u to keep the flow on its curved
        path along the surface, with the normal n. And whatever speed w toward the wall is left there, by
        extrapolation, is stopped: that raises the pressure by rho |u| w / 2, the dynamic pressure of a
        stream that meets the wall head-on. Without this, waves between the wall and the next cell grow. It
        counts as far as the wall closes the cell: past the edge of a fin that takes up part of the cell, air
        may well move toward it.
        """
        cell = w[:, GHOST:-GHOST, GHOST:-GHOST, GHOST:-GHOST].reshape(5, -1)[:, self._wall_cell]
        rho, v, p = cell[0], cell[1:4], cell[4]
        at_wall = v if beside is None else beside[1:4, -v.shape[1] :]
        bend = (v * torch.einsum("cij,jc->ic", self._bending, v)).sum(0)
        speed = torch.minimum(torch.linalg.vector_norm(v, dim=0), torch.sqrt(GAMMA * p / rho))
        stopped = 0.5 * self._closed * speed * (at_wall * self._into_wall).sum(0)
        return torch.maximum(p + rho * (stopped - bend), 0.3 * p)


class EulerSolver:
    """Multigrid solution on a hierarchy of grids that each drop every other line of the finer one.

    ``state`` holds (rho, rho u, rho E) of the cells of ``levels[0]``, the finest.
    """

    def __init__(self, mesh: TriMesh, edges: tuple[np.ndarray, ...], mach: float, flow: np.ndarray, *,
                 symmetric: bool, device, dtype=torch.float32, levels: int = 4):
        free = freestream(mach, flow)
        grids = [Grid(*(e[:: 2**k] for e in edges)) for k in range(levels)]
        cuts = [cut_cells(mesh, grid) for grid in grids]
        self.levels = [EulerLevel(grid, cut, free, symmetric=symmetric, second_order=k == 0, device=device, dtype=dtype)
                       for k, (grid, cut) in enumerate(zip(grids, cuts))]
        self._free = conserved(self.levels[0].free.reshape(5, 1, 1, 1))
        # For every grid but the last: the cells that exchange with the next one, and their share in the cells of that.
        self._linked, self._shares = [], []
        for level, grid, cut, coarse in zip(self.levels, grids, cuts, cuts[1:]):
            self._linked.append(level.fluid * level.tensor(_same_side(grid, cut, coarse)))
            self._shares.append(level.tensor(_share_of_eight(grid)) * self._linked[-1])
        self.residual = float("inf")    # of the finest grid: mean rate of change of density, over that of the first cycle
        self._first_residual: float | None = None
        self.state = self._irrotational(potential_flow(self.levels, cuts)) if mach < 1.0 else self._from_coarser()

    def advance(self) -> None:
        """One multigrid cycle."""
        self.state = self._cycle(0, self.state)

    # -- first guess ---------------------------------------------------------------------------

    def _irrotational(self, velocity: Tensor) -> Tensor:
        """State of air that has reached ``velocity`` from the free stream without losses."""
        finest = self.levels[0]
        speed = torch.linalg.vector_norm(velocity, dim=0)
        velocity = velocity * (_FASTEST / speed.clamp_min(_FASTEST))                # air of constant density gets faster than real air can
        heat = 1.0 + 0.5 * (GAMMA - 1.0) * ((finest.free[1:4] ** 2).sum() - (velocity * velocity).sum(0))       # temperature over that of the stream
        w = torch.cat([(heat ** (1.0 / (GAMMA - 1.0)))[None], velocity, (heat ** (GAMMA / (GAMMA - 1.0)))[None] / GAMMA])
        return finest.joined(torch.lerp(self._free.expand_as(w), conserved(w), finest.fluid))

    def _from_coarser(self) -> Tensor:
        """A few cycles on each of the coarser grids, coarsest first."""
        u = self._free.expand(5, *self.levels[-1].shape).clone()
        for k in range(len(self.levels) - 1, 0, -1):
            for _ in range(_START):
                u = self._cycle(k, u)
            finer = self.levels[k - 1]
            u = finer.joined(torch.lerp(self._free.expand(5, *finer.shape), _to_finer(u), finer.fluid))
        return u

    # -- iteration -----------------------------------------------------------------------------

    def _smooth(self, k: int, u: Tensor, forcing: Tensor | float, steps: int) -> Tensor:
        level = self.levels[k]
        stages, cfl = _STAGES[level.second_order]
        for _ in range(steps):
            w = level.primitive(u)
            dt, start = level.time_step(w, cfl), u
            for stage in stages:
                u = start + (stage * dt) * (level.rate(w) + forcing)
                w = level.primitive(u)
        return u

    def _cycle(self, k: int, u: Tensor, forcing: Tensor | float = 0.0) -> Tensor:
        """One multigrid cycle for the solution on grid ``k``."""
        u = self._smooth(k, u, forcing, 1 if k == 0 else _SWEEPS)
        if k + 1 == len(self.levels):
            return u
        fine, coarse = self.levels[k], self.levels[k + 1]
        rate = (fine.rate(fine.primitive(u)) + forcing) * fine.fluid
        if k == 0:
            size = float(rate[0].abs().mean())
            self._first_residual = self._first_residual or size
            self.residual = size / self._first_residual
        start, residual = self._restrict(k, u, rate)
        source = residual - coarse.rate(coarse.primitive(start))
        change = (self._cycle(k + 1, start, source) - start) * coarse.fluid
        corrected = u + _to_finer(change) * self._linked[k]
        safe = ((corrected[0] > 0.3 * u[0]) & (corrected[4] > 0.3 * u[4])).to(u.dtype)
        return fine.joined(torch.lerp(u, corrected, safe))

    def _restrict(self, k: int, u: Tensor, rate: Tensor) -> tuple[Tensor, Tensor]:
        """State averaged over the air, and rate averaged over all of each cell of the next grid."""
        fine, coarse = self.levels[k], self.levels[k + 1]
        air = self._shares[k] * fine.volume
        total = _sum_of_eight(air[None])
        state = _sum_of_eight(u * air) / total.clamp_min(1e-12)
        there = (total > 1e-6).to(u.dtype) * coarse.fluid
        return coarse.joined(torch.lerp(self._free.expand_as(state), state, there)), _sum_of_eight(rate * fine.portion * self._shares[k])


# --- between a grid and the next coarser one ------------------------------------------------------


def _share_of_eight(grid: Grid) -> np.ndarray:
    """Volume of each cell over that of the eight that make up a cell of the next coarser grid."""
    x, y, z = (w / np.repeat(w[::2] + w[1::2], 2) for w in grid.widths)
    return np.multiply.outer(np.multiply.outer(x, y), z)


def _same_side(grid: Grid, cut: CutCells, coarse: CutCells) -> np.ndarray:
    """False for cells that a thin part separates from the air in the cell of the next coarser grid around them."""
    out = np.ones(grid.shape, bool)
    for eighth in np.ndindex(2, 2, 2):
        cell = 2 * coarse.kept.cell + eighth
        centre = grid.points(cell) + cut.offset[(slice(None), *cell.T)].T
        out[tuple(cell.T)] = ((centre - coarse.kept.point) * coarse.kept.normal).sum(1) > 0.0
    return out


def _sum_of_eight(field: Tensor) -> Tensor:
    """Sum of (n, nx, ny, nz) over the eight cells that make up each cell of the next coarser grid."""
    for d in (1, 2, 3):
        pairs = field.unflatten(d, (-1, 2))
        field = pairs.select(d + 1, 0) + pairs.select(d + 1, 1)
    return field


def _to_finer(field: Tensor) -> Tensor:
    """Gives the eight cells within each cell of (n, nx, ny, nz) its value."""
    for d in (1, 2, 3):
        field = field.repeat_interleave(2, dim=d)
    return field
