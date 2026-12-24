r"""Low-speed flow around a body by the lattice Boltzmann method, on nested grids of cubic cells.

Every cell holds 27 populations f_i of particles that move to one neighbour each per time step
(the D3Q27 lattice). Between steps they collide: density, velocity and covariance of the particle
speeds are measured, the covariance is relaxed toward its equilibrium at the rate set by the
viscosity, and the populations are rebuilt as those of a Gaussian with these three. All cumulants
of higher order are thereby zero, which is the cumulant method of Geier et al. (Comput. Math. Appl.
70, 2015) with their rates at one. It is second-order accurate and, unlike simpler collisions, keeps
stable at high Reynolds numbers: what the grid cannot carry is dissipated, helped by Smagorinsky's
eddy viscosity.

**Nested grids.** Each finer box has half the cell size and takes two steps for one of the grid
around it. Populations entering it are spread evenly over the eight cells that replace one, those
leaving it are averaged back, so mass and momentum are conserved (Rohde et al., Int. J. Numer.
Methods Fluids 51, 2006).

**Walls.** Populations that would cross the surface are reflected with the exact distance to it
(Bouzidi, Firdaouss & Lallemand, Phys. Fluids 13, 2001), which makes the air stick to the wall. At
flight Reynolds numbers the boundary layer is thinner than a cell and sticking would slow a layer
many times too thick. The wall then moves along with the air next to it (Ladd, J. Fluid Mech. 271,
1994), so it holds it back normal to the surface only: the flow slips, and leaves the body at
edges but not on smooth surfaces. Along the edges of plates thinner than a cell, such as fins, the wall
moves with the air altogether. The air in the cells there mostly goes past such an edge. Held back, it
would push with the pressure rho c u of a sudden stop instead of rho u^2 / 2, many times too much, and the
plate would lose its lift.

Units: lattice units of the finest grid, that is its cell size, its time step and density one.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as nnf
from torch import Tensor

from ...geometry.model import TriMesh
from .voxel import Grid, immerse
from .voxel import Walls as Links

STEPS = np.array(list(itertools.product((-1, 0, 1), repeat=3)))         # the opposite of i is 26 - i
WEIGHTS = np.prod(np.where(STEPS == 0, 2.0 / 3.0, 1.0 / 6.0), axis=1)
SOUND = 3.0**-0.5                                                       # speed of sound, cells per step
GHOST = 2                                                               # layers around every box
_BLOCK, _BLOCK_GPU = 16_000, 1_000_000                                  # cells collided at once, to stay in the cache of a CPU and to save memory on a GPU
_POWERS = list(itertools.product(range(3), repeat=3))
_MOMENTS = np.array([[np.prod([float(c) ** p for c, p in zip(step, power)]) for step in STEPS] for power in _POWERS])
_SECOND = np.concatenate([np.ones((1, 27)), STEPS.T, STEPS.T**2, STEPS[:, [0]].T * STEPS[:, 1:].T, [STEPS[:, 1] * STEPS[:, 2]]])


def _gaussian_moments(rho: Tensor, u: tuple[Tensor, ...], c: tuple[tuple[Tensor, ...], ...]) -> Tensor:
    """Moments rho E[x^a y^b z^c], a, b, c up to 2, of a Gaussian with mean ``u`` and covariance ``c``.

    One power after another by Stein's lemma, E[x g] = u E[g] + sum_j cov(x, x_j) E[dg/dx_j].
    """
    m = {(0, 0, 0): rho}
    for power in _POWERS[1:]:
        k = max(d for d in range(3) if power[d])
        rest = tuple(p - (d == k) for d, p in enumerate(power))
        value = u[k] * m[rest]
        for j in range(3):
            if rest[j]:
                value = torch.addcmul(value, c[j][k], m[tuple(p - (d == j) for d, p in enumerate(rest))], value=rest[j])
        m[power] = value
    return torch.stack([m[p] for p in _POWERS])


class Box:
    """One grid: (27, nx, ny, nz) populations after the last collision, ghost layers included."""

    def __init__(self, shape: tuple[int, ...], viscosity: float, *, smagorinsky: float = 0.0, device="cpu", dtype=torch.float32):
        self.shape = tuple(int(n) for n in shape)
        self.relaxation, self.eddy = 3.0 * viscosity + 0.5, 18.0 * smagorinsky**2
        self.f = torch.zeros(27, *self.shape, device=device, dtype=dtype)
        self._next = torch.zeros_like(self.f)
        self._measure, self._rebuild = (torch.as_tensor(a, dtype=dtype, device=device) for a in (_SECOND, np.linalg.inv(_MOMENTS)))
        inner = [n - 2 * GHOST for n in self.shape]
        thick = max(1, (_BLOCK if self.f.device.type == "cpu" else _BLOCK_GPU) // (inner[1] * inner[2]))
        self._slabs = [(slice(GHOST + i, GHOST + min(i + thick, inner[0])), slice(i, i + thick)) for i in range(0, inner[0], thick)]

    def equilibrium(self, rho: Tensor, u: tuple[Tensor, ...]) -> Tensor:
        """Populations (27, N) of air at rest relative to its mean motion, for (N,) density and velocities."""
        third, none = torch.full_like(rho, 1.0 / 3.0), torch.zeros_like(rho)
        return self._rebuild @ _gaussian_moments(rho, u, tuple(tuple(third if i == j else none for j in range(3)) for i in range(3)))

    def fill(self, state: Tensor) -> None:
        """Sets every cell to equilibrium at (rho, u, v, w). Populations that enter through the outer
        boundary keep this state, because nothing ever streams into the outermost ghost layer."""
        still = self.equilibrium(state[:1], tuple(state[1:].reshape(3, 1))).reshape(27, 1, 1, 1)
        self.f[:], self._next[:] = still, still

    def stream(self, walls: "Walls | None" = None) -> None:
        """Moves every population one step and reflects those that meet the wall."""
        for i, step in enumerate(STEPS):
            to = tuple(slice(max(c, 0), n + min(c, 0)) for c, n in zip(step, self.shape))
            start = tuple(slice(max(-c, 0), n + min(-c, 0)) for c, n in zip(step, self.shape))
            self._next[(i, *to)] = self.f[(i, *start)]
        if walls is not None:
            walls.reflect(self.f, self._next)
        self.f, self._next = self._next, self.f

    def collide(self, damping: tuple[Tensor, Tensor] | None = None) -> None:
        """Relaxes all cells inside the ghost layers.

        ``damping`` is a share (nx, ny, nz) by which density and velocity are pulled toward the
        given undisturbed (rho, u, v, w) in every step.
        """
        for slab, inside in self._slabs:
            part = self.f[:, slab, GHOST:-GHOST, GHOST:-GHOST]
            pull = None if damping is None else (damping[0][inside].reshape(-1), damping[1])
            part.copy_(self._relaxed(part.reshape(27, -1), pull).reshape(part.shape))

    def _relaxed(self, f: Tensor, pull: tuple[Tensor, Tensor] | None) -> Tensor:
        rho, ux, uy, uz, xx, yy, zz, xy, xz, yz = (self._measure @ f).unbind(0)
        per = 1.0 / rho
        ux, uy, uz = ux * per, uy * per, uz * per
        xx, yy, zz, xy, xz, yz = (
            torch.addcmul(q * per, a, b, value=-1.0) for q, a, b in ((xx, ux, ux), (yy, uy, uy), (zz, uz, uz), (xy, ux, uy), (xz, ux, uz), (yz, uy, uz)))
        mean = (xx + yy + zz).mul_(1.0 / 3.0)
        xx, yy, zz = xx - mean, yy - mean, zz - mean
        if self.eddy > 0.0:                         # relaxation time with the eddy viscosity of the local strain (Hou et al., 1996)
            strain = (xx * xx).addcmul_(yy, yy).addcmul_(zz, zz).addcmul_(xy, xy, value=2.0).addcmul_(xz, xz, value=2.0).addcmul_(yz, yz, value=2.0)
            time = strain.mul_(2.0).sqrt_().mul_(self.eddy).add_(self.relaxation**2).sqrt_().add_(self.relaxation).mul_(0.5)
            keep = 1.0 - time.reciprocal_()
        else:
            keep = 1.0 - 1.0 / self.relaxation
        xx, yy, zz = (q * keep + 1.0 / 3.0 for q in (xx, yy, zz))       # the mean goes to equilibrium at once, which damps sound
        xy, xz, yz = xy * keep, xz * keep, yz * keep
        if pull is not None:
            share, still = pull
            rho, ux, uy, uz = (q + share * (s - q) for q, s in zip((rho, ux, uy, uz), still))
        return self._rebuild @ _gaussian_moments(rho, (ux, uy, uz), ((xx, xy, xz), (xy, yy, yz), (xz, yz, zz)))

    def density_and_velocity(self) -> tuple[Tensor, Tensor]:
        """(nx, ny, nz) and (3, nx, ny, nz) of all cells, ghost layers included."""
        m = torch.tensordot(self._measure[:4], self.f, dims=1)
        return m[0], m[1:] / m[0]


class Walls:
    """The L steps of a grid that end on the surface, and what their populations do there."""

    def __init__(self, mesh: TriMesh, grid: Grid, *, slip: bool, device="cpu", dtype=torch.float32):
        moving = np.flatnonzero((STEPS != 0).any(1))
        self.solid, links = immerse(mesh, grid, STEPS[moving])
        edge = _edge_on(self.solid, links, moving[links.direction]) if slip else np.zeros(len(links), bool)
        inside = np.flatnonzero(((links.cell >= GHOST) & (links.cell < np.array(grid.shape) - GHOST)).all(1))
        links, edge = links[inside], edge[inside]
        self.slip, self.point, step = slip, links.point, STEPS[moving][links.direction]
        i, size = moving[links.direction], self.solid.size
        at = np.ravel_multi_index(tuple(links.cell.T), grid.shape)
        behind = np.ravel_multi_index(tuple((links.cell - step).T), grid.shape)
        met = np.zeros((27, size), bool)
        met[i, at] = True
        # Closer than half a step the reflected population is interpolated with the one behind it.
        free_behind = ~self.solid.ravel()[behind] & ~met[26 - i, at]
        q = np.where(free_behind, links.fraction, np.maximum(links.fraction, 0.5))
        close = q < 0.5

        real = lambda a: torch.as_tensor(np.asarray(a, float), device=device, dtype=dtype)  # noqa: E731
        index = lambda a: torch.as_tensor(np.asarray(a, np.int64), device=device)  # noqa: E731
        self._back, self._hit, self._other = index((26 - i) * size + at), index(i * size + at), index(np.where(close, i * size + behind, (26 - i) * size + at))
        self._share, self._other_share = real(np.where(close, 2.0 * q, 0.5 / q)), real(np.where(close, 1.0 - 2.0 * q, 1.0 - 0.5 / q))
        push = 6.0 * WEIGHTS[i] * np.where(close, 1.0, 0.5 / q)
        along = step - np.where(edge, 0.0, (step * links.normal).sum(1))[:, None] * links.normal
        cells, owner = np.unique(at, return_inverse=True)
        self._cells, self._owner = index(cells), index(owner)
        self._along = real(along.T)
        self._drag_along = real((push[:, None] * along).T)              # change of a population per unit velocity of the wall
        self._velocities = real(STEPS.T)
        self._rest = real(2.0 * WEIGHTS[i])
        # Each reflection stands for a piece of wall. Over all steps the pieces add up to the surface.
        facing = -(step * links.normal).sum(1)
        self.area = -(6.0 * WEIGHTS[i] * facing)[:, None] * links.normal      # (L, 3) in cell faces, into the body
        self.exchange = torch.zeros(len(i), device=device, dtype=dtype)

    def reflect(self, f: Tensor, streamed: Tensor) -> None:
        """Fills in the populations of ``streamed`` that would have come out of the wall."""
        flat = f.reshape(-1)
        hit = flat[self._hit]
        back = torch.addcmul(self._share * hit, self._other_share, flat[self._other])
        if self.slip:
            near = f.reshape(27, -1)[:, self._cells]
            momentum = (self._velocities @ near)[:, self._owner]
            back -= (self._drag_along * momentum).sum(0)
        streamed.reshape(-1)[self._back] = back
        self.exchange = hit + back - self._rest                         # momentum handed over along each step

    def pressure(self) -> Tensor:
        """Normal stress (L,) on the pieces of wall during the last step, less the undisturbed pressure."""
        return self.exchange / (3.0 * self._rest)

    def friction(self) -> Tensor:
        """Force (3, L) along the surface on the pieces of wall during the last step."""
        return self.exchange * self._along


def _edge_on(solid: np.ndarray, links: Links, i: np.ndarray) -> np.ndarray:
    """Which of the steps ``i`` meet the edge of a plate thinner than a cell."""
    number = lambda cell, i: 27 * np.ravel_multi_index(tuple(cell.T), solid.shape, mode="clip") + i  # noqa: E731
    numbers = number(links.cell, i)
    order = np.argsort(numbers)

    def met(cell: np.ndarray, i: np.ndarray | int) -> np.ndarray:
        """Normal of the wall that step ``i`` from these cells meets, zero if there is none."""
        wanted = number(cell, i)
        at = order[np.searchsorted(numbers, wanted, sorter=order).clip(max=len(order) - 1)]
        return np.where((numbers[at] == wanted)[:, None], links.normal[at], 0.0)

    dot = lambda a, b: (a * b).sum(1)  # noqa: E731
    behind = links.cell + STEPS[i]
    through = ~solid[tuple(behind.T)]
    # Steps across a plate and back meet its two faces, which look away from each other. So do steps from either side to a cell in it.
    facing = dot(links.normal, met(behind, 26 - i))
    plate, edge = through & (facing < -0.5), np.zeros(len(i), bool)
    for k in range(14, 27):
        one, other = met(behind + STEPS[k], 26 - k), met(behind - STEPS[k], k)
        inside = ~through & (dot(one, other) < -0.5)
        plate |= inside
        edge |= inside & (np.abs(dot(one, links.normal)) < 0.5)
    beside = np.zeros(solid.shape, bool)
    beside[tuple(links.cell[plate].T)] = True
    return edge | through & (facing > -0.5) & (beside[tuple(links.cell.T)] | beside[tuple(behind.T)])


class NestedFlow:
    """Flow around a body on boxes nested in each other, coarsest first.

    Args:
        mesh: the body, in m.
        spacing: cell size of the finest box, m.
        margins: for every box, finest first, its distance from the body toward -x, +x, -y, +y, -z, +z, m.
        speed: of the undisturbed air, cells per step.
        flow: its direction, a unit vector.
        viscosity: in the finest box, cells^2 per step.
        symmetric: compute only y > 0.
        slip: let the air slide along the wall.
    """

    def __init__(self, mesh: TriMesh, spacing: float, margins: list[np.ndarray], speed: float, flow: np.ndarray, viscosity: float, *,
                 symmetric: bool, slip: bool, smagorinsky: float = 0.0, device="cpu", dtype=torch.float32):
        self.spacing, self.symmetric, self.speed = spacing, symmetric, speed
        self.ranges = nested_ranges(mesh, spacing, margins, symmetric)
        depth = len(self.ranges)
        self.boxes = [Box(tuple(b - a + 2 * GHOST), viscosity / 2 ** (depth - 1 - k), smagorinsky=smagorinsky, device=device, dtype=dtype)
                      for k, (a, b) in enumerate(self.ranges)]
        self.undisturbed = torch.as_tensor([1.0, *(speed * np.asarray(flow, float))], device=device, dtype=dtype)
        for box in self.boxes:
            box.fill(self.undisturbed)
        self.walls = Walls(mesh, self.grid(depth - 1), slip=slip, device=device, dtype=dtype)
        self._damping = self._edge_damping(), self.undisturbed
        self._mirror = torch.as_tensor([int(np.flatnonzero((STEPS == s * [1, -1, 1]).all(1))[0]) for s in STEPS], device=device)

    @property
    def steps_per_advance(self) -> int:
        """Steps of the finest box in one step of the coarsest."""
        return 2 ** (len(self.boxes) - 1)

    def grid(self, k: int, *, ghosts: bool = True) -> Grid:
        """Cells of box ``k``, with or without its ghost layers."""
        size, layers = self.spacing * 2 ** (len(self.ranges) - 1 - k), GHOST if ghosts else 0
        first, last = self.ranges[k]
        return Grid.uniform((first - layers) * size, size, tuple(last - first + 2 * layers))

    def _edge_damping(self) -> Tensor:
        """Share of the disturbance removed per step near the outer boundary, which would reflect it."""
        box, layers, most = self.boxes[0], 4, 0.3
        distance = np.full([n - 2 * GHOST for n in box.shape], np.inf)
        for d, n in enumerate(distance.shape):
            i = np.arange(n) + 0.5
            nearest = n - i if d == 1 and self.symmetric else np.minimum(i, n - i)
            distance = np.minimum(distance, nearest.reshape([-1 if k == d else 1 for k in range(3)]))
        return torch.as_tensor(most * np.clip(1.0 - distance / layers, 0.0, 1.0) ** 2, device=box.f.device, dtype=box.f.dtype)

    def advance(self, k: int = 0) -> None:
        """One step of box ``k`` and two of the box inside it."""
        box, finest = self.boxes[k], k + 1 == len(self.boxes)
        if not finest:
            self._enter(k)
            self.advance(k + 1)
            self.advance(k + 1)
            self._leave(k)
        box.stream(self.walls if finest else None)
        box.collide(self._damping if k == 0 else None)
        if self.symmetric:
            box.f[:, :, GHOST - 1] = box.f[:, :, GHOST][self._mirror]

    # -- exchange between boxes ----------------------------------------------------------------

    def _sides(self, k: int):
        """Sides of the box inside box ``k``: axis, sense, the other axes, range of coarse cells inside."""
        origin = self.ranges[k][0] - GHOST
        low, high = (q // 2 - origin for q in self.ranges[k + 1])
        for d in range(3):
            for sense in (-1, 1):
                if not (self.symmetric and d == 1 and sense < 0):
                    yield d, sense, [e for e in range(3) if e != d], low, high

    def _enter(self, k: int) -> None:
        """Fills the ghost layers of the inner box with the populations about to enter it."""
        outer, inner = self.boxes[k].f, self.boxes[k + 1].f
        for d, sense, (e, g), low, high in self._sides(k):
            layer, into = (low[d] - 1, 0) if sense < 0 else (high[d], inner.shape[d + 1] - GHOST)
            entering = np.flatnonzero(STEPS[:, d] == -sense).tolist()
            source = outer.select(d + 1, int(layer))[entering]
            source = source[:, low[e] - 1 : high[e] + 1, low[g] - 1 : high[g] + 1]
            spread = source.repeat_interleave(2, 1).repeat_interleave(2, 2).unsqueeze(d + 1)
            inner.narrow(d + 1, int(into), GHOST)[entering] = spread.expand(*(GHOST if a == d + 1 else -1 for a in range(4)))

    def _leave(self, k: int) -> None:
        """Hands the populations that left the inner box back to the cells they set out from."""
        outer, inner = self.boxes[k].f, self.boxes[k + 1].f
        for d, sense, (e, g), low, high in self._sides(k):
            layer, start = (low[d], 0) if sense < 0 else (high[d] - 1, inner.shape[d + 1] - GHOST)
            leaving = np.flatnonzero(STEPS[:, d] == sense).tolist()
            mean = nnf.avg_pool2d(inner.narrow(d + 1, int(start), GHOST)[leaving].mean(d + 1), 2)
            target = outer.select(d + 1, int(layer))
            for row, i in enumerate(leaving):
                a, b = 1 + STEPS[i, e], 1 + STEPS[i, g]
                target[i, low[e] : high[e], low[g] : high[g]] = mean[row, a : a + high[e] - low[e], b : b + high[g] - low[g]]


def nested_ranges(mesh: TriMesh, spacing: float, margins: list[np.ndarray], symmetric: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """First and last-plus-one cell of every box along the three axes, coarsest first.

    Each box counts in its own cells from the origin. Boxes start and end on cells of the one around
    them and keep two of its cells between them.
    """
    low, high = mesh.vertices.min(0), mesh.vertices.max(0)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for k, margin in enumerate(margins):
        size, margin = spacing * 2 ** (k + 1), np.asarray(margin, float)
        a, b = np.floor((low - margin[0::2]) / size).astype(int), np.ceil((high + margin[1::2]) / size).astype(int)
        if out:
            a, b = np.minimum(a, (out[-1][0] // 2 - 2) // 2), np.maximum(b, -(-(out[-1][1] // 2 + 2) // 2))
        if symmetric:
            a[1] = 0
        out.append((2 * a, 2 * b))
    return out[::-1]
