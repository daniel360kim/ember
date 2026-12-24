"""The Euler solver against exact gas dynamics."""

import numpy as np
import pytest
import torch
from cfd_shapes import box, cone, finned_rocket, joined, sphere
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ember_sim.aero.cfd.cutcell import cut_cells
from ember_sim.aero.cfd.euler import GHOST, EulerLevel, EulerSolver, conserved, freestream, hllc, primitive
from ember_sim.aero.cfd.grids import stretched_edges
from ember_sim.aero.cfd.voxel import Grid
from ember_sim.aero.flow import cone_flow
from ember_sim.geometry.mesh import skin_mesh

GAMMA = 1.4
DOWN = np.array([0.0, 0.0, -1.0])


def level_around(mesh, edges, mach: float) -> EulerLevel:
    grid = Grid(*edges)
    return EulerLevel(grid, cut_cells(mesh, grid), freestream(mach, DOWN), symmetric=False, second_order=True, device="cpu", dtype=torch.float64)


def exact_riemann(left, right, s):
    """Density, velocity and pressure at x / t = ``s`` (Toro, Riemann Solvers and Numerical Methods, ch. 4)."""
    g1, g2 = (GAMMA - 1) / (2 * GAMMA), (GAMMA + 1) / (2 * GAMMA)

    def wave(p, state):
        rho, _, pk = state
        a = np.sqrt(GAMMA * pk / rho)
        if p > pk:
            return (p - pk) * np.sqrt(2 / ((GAMMA + 1) * rho) / (p + (GAMMA - 1) / (GAMMA + 1) * pk))
        return 2 * a / (GAMMA - 1) * ((p / pk) ** g1 - 1)

    p = brentq(lambda p: wave(p, left) + wave(p, right) + right[1] - left[1], 1e-6, 10.0)
    u = 0.5 * (left[1] + right[1]) + 0.5 * (wave(p, right) - wave(p, left))
    out = np.empty((3, len(s)))
    for sign, state in ((1, left), (-1, right)):                    # mirror the right side
        rho, uk, pk = state[0], sign * state[1], state[2]
        x, v, a = sign * s, sign * u, np.sqrt(GAMMA * pk / rho)
        side = x <= v
        if p > pk:
            behind = rho * (p / pk + (GAMMA - 1) / (GAMMA + 1)) / ((GAMMA - 1) / (GAMMA + 1) * p / pk + 1)
            front = uk - a * np.sqrt(g2 * p / pk + g1)
            values = np.where(x < front, [[rho], [uk], [pk]], [[behind], [v], [p]])
        else:
            behind, slow = rho * (p / pk) ** (1 / GAMMA), a * (p / pk) ** g1
            inside = 2 / (GAMMA + 1) + (GAMMA - 1) / ((GAMMA + 1) * a) * (uk - x)
            fan = np.stack([rho * inside ** (2 / (GAMMA - 1)), 2 / (GAMMA + 1) * (a + (GAMMA - 1) / 2 * uk + x), pk * inside ** (2 * GAMMA / (GAMMA - 1))])
            values = np.where(x < uk - a, [[rho], [uk], [pk]], np.where(x > v - slow, [[behind], [v], [p]], fan))
        values[1] *= sign
        out[:, side] = values[:, side]
    return out


def shock_tube(cells: int) -> float:
    """Mean error of density in Sod's problem, run in a square duct between solid blocks."""
    h, far = 1.0 / cells, 3.0
    blocks = joined(box([-1, -1, -far], [0, 1, far]), box([2 * h, -1, -far], [1, 1, far]), box([0, -1, -far], [2 * h, 0, far]), box([0, 2 * h, -far], [2 * h, 1, far]))
    edges = (h * np.arange(-2, 5.0), h * np.arange(-2, 5.0), np.linspace(-0.8, 1.2, 2 * cells + 1))
    level = level_around(blocks, edges, 0.0)
    z = level.grid.centres[2]
    left, right = np.array([1.0, 0.0, 1 / GAMMA]), np.array([0.125, 0.0, 0.1 / GAMMA])
    state = np.where(z < 0, left[:, None], right[:, None])
    w = np.stack([state[0], 0 * z, 0 * z, state[1], state[2]])[:, None, None] * np.ones((5, *level.shape))
    u, t, end = conserved(torch.as_tensor(w)), 0.0, 0.25
    while t < end - 1e-12:
        dt = min(0.4 * h / 2.0, end - t)
        first = u + dt * level.rate(level.primitive(u))
        u, t = 0.5 * (u + first + dt * level.rate(level.primitive(first))), t + dt
    middle = np.abs(z) < 0.6                                        # the undisturbed left state enters at z = 1.2
    duct = primitive(u)[:, 2:4, 2:4].numpy()[..., middle]
    assert np.abs(duct - duct[:, :1, :1]).max() < 1e-5, "the flow must stay one-dimensional"
    return float(np.abs(duct[0, 0, 0] - exact_riemann(left, right, z / end)[0][middle]).mean())


def test_shock_tube_converges_to_the_exact_solution():
    coarse, fine = shock_tube(40), shock_tube(80)
    assert fine < 0.006                                             # mean density is 0.5
    assert coarse / fine > 1.7, "first order is the limit with shocks"


def test_flux_is_consistent_and_upwind():
    w = torch.tensor([[1.2], [0.3], [-0.1], [0.2], [0.8]], dtype=torch.float64)
    rho, u, v, k, p = w[:, 0]
    e = p / 0.4 + 0.5 * rho * (u * u + v * v + k * k)
    physical = torch.stack([rho * v, rho * v * u, rho * v * v + p, rho * v * k, (e + p) * v])
    torch.testing.assert_close(hllc(w, w, 1)[:, 0], physical, rtol=1e-12, atol=1e-12)
    fast, other = w * torch.tensor([1, 0, 0, 10.0, 1])[:, None], w * torch.tensor([2, 0, 0, 10.0, 3])[:, None]
    torch.testing.assert_close(hllc(fast, other, 2), hllc(fast, fast, 2), rtol=1e-12, atol=1e-12)


def test_air_at_rest_stays_at_rest_around_any_shape():
    mesh = skin_mesh(finned_rocket(fins=3, rotation=0.4, body=2.0))
    edges = stretched_edges(mesh, 1 / 8, 5.0, multiple=1, symmetric=False)
    level = level_around(mesh, edges, 0.0)
    u = conserved(level.free.reshape(5, 1, 1, 1)).expand(5, *level.shape).clone()
    assert level.rate(level.primitive(u)).abs().max() < 1e-12


def test_no_mass_or_energy_is_lost_at_the_wall():
    """Any disturbance that does not reach the outer boundary leaves the totals alone, also where small
    cells have joined neighbours of another size."""
    mesh = skin_mesh(finned_rocket(fins=3, rotation=0.4, body=2.0))
    edges = stretched_edges(mesh, 1 / 8, 5.0, multiple=1, symmetric=False)
    level = level_around(mesh, edges, 0.5)
    x, y, z = np.meshgrid(*level.grid.centres, indexing="ij")
    bump = 0.2 * np.exp(-((x**2 + y**2) / 1.5 + (z - 2.0) ** 2 / 4.0) ** 2)
    wave = np.stack([np.sin(3 * x + y), np.cos(2 * y), np.sin(z - x), np.cos(x * y), np.sin(2 * z)])
    w = level.free.numpy()[:, None, None, None] * np.ones(x.shape) + bump * wave
    u = level.joined(conserved(torch.as_tensor(w)))
    volume = torch.as_tensor(np.multiply.outer(np.multiply.outer(*level.grid.widths[:2]), level.grid.widths[2]))
    counted = level.air.copy()
    counted.reshape(-1)[level.small.numpy()] = False               # their share is in the hosts
    change = level.rate(level.primitive(u)) * volume * torch.as_tensor(counted)
    for k in (0, 4):
        assert abs(float(change[k].sum())) < 1e-9 * float(change[k].abs().sum())


def steady(mesh, mach, edges, cycles, flow=DOWN):
    solver = EulerSolver(mesh, edges, mach, flow, symmetric=True, device="cpu")
    for _ in range(cycles):
        solver.advance()
    level = solver.levels[0]
    w = level.primitive(solver.state)
    cp = (level.wall_pressure(w).double().numpy() - 1 / GAMMA) / (0.5 * mach**2)
    field = (w[4, GHOST:-GHOST, GHOST:-GHOST, GHOST:-GHOST].double().numpy() - 1 / GAMMA) / (0.5 * mach**2)
    return solver, level, cp, field


def taylor_maccoll(half_angle: float, mach: float) -> tuple[float, float]:
    """Shock angle (rad) and surface pressure coefficient of a cone, by integrating inward from the shock."""

    def surface(shock):
        normal = mach * np.sin(shock)
        turn = np.arctan(2 / np.tan(shock) * (normal**2 - 1) / (mach**2 * (GAMMA + np.cos(2 * shock)) + 2))
        behind = np.sqrt((1 + 0.2 * normal**2) / (1.4 * normal**2 - 0.2)) / np.sin(shock - turn)
        speed = 1 / np.sqrt(5 / behind**2 + 1)
        v0 = speed * np.array([np.cos(shock - turn), -np.sin(shock - turn)])

        def rate(t, v):
            a = 0.2 * (1 - v @ v)
            return [v[1], (v[1] ** 2 * v[0] - a * (2 * v[0] + v[1] / np.tan(t))) / (a - v[1] ** 2)]

        on_cone = lambda t, v: v[1]  # noqa: E731
        on_cone.terminal = True
        s = solve_ivp(rate, [shock, 1e-3], v0, events=on_cone, rtol=1e-9, atol=1e-11)
        v = s.y_events[0][0][0]
        total = lambda m2: (1 + 0.2 * m2) ** 3.5  # noqa: E731
        p = (1 + 7 / 6 * (normal**2 - 1)) * total(behind**2) / total(5 * v**2 / (1 - v**2))
        return s.t_events[0][0], (p - 1) / (0.7 * mach**2)

    shock = brentq(lambda b: surface(b)[0] - half_angle, np.arcsin(1 / mach) + 1e-3, np.radians(60))
    return shock, surface(shock)[1]


def test_cone_flow_agrees_with_the_one_of_the_engineering_model():
    """Two independent integrations of the Taylor-Maccoll equation."""
    for angle, mach in ((10.0, 2.0), (15.0, 2.0), (20.0, 3.0)):
        _, cp = taylor_maccoll(np.radians(angle), mach)
        assert 1 + 0.7 * mach**2 * cp == pytest.approx(float(cone_flow(mach, np.radians(angle))[0]), rel=1e-3)


def test_supersonic_cone():
    """Shock angle and surface pressure with 12 cells across the base."""
    mach, half_angle = 2.0, np.radians(15)
    mesh, width = cone(half_angle), 2 * np.tan(half_angle)
    edges = stretched_edges(mesh, width / 12, 1.0, multiple=8, symmetric=True)
    _, level, cp, field = steady(mesh, mach, edges, 25)
    shock, expected = taylor_maccoll(half_angle, mach)

    z, size = level.point[:, 2], np.linalg.norm(level.area, axis=1)
    side = (z > 0.1) & (z < 0.6) & (level.area[:, 2] < 0)           # clear of the unresolved tip and the base
    assert np.average(cp[side], weights=size[side]) == pytest.approx(expected, rel=0.02)
    assert np.sqrt(np.average((cp[side] - expected) ** 2, weights=size[side])) < 0.1 * expected

    # The shock is where the pressure has risen by half the jump of an oblique shock at that angle.
    half_jump = 0.5 * 7 / 6 * ((mach * np.sin(shock)) ** 2 - 1) / (0.7 * mach**2)
    x, _, stations = level.grid.centres
    angles = []
    for k in np.flatnonzero((stations > 0.1) & (stations < 0.5)):
        line = field[:, 0, k]
        i = np.flatnonzero(line > half_jump).max()
        at = np.interp(half_jump, line[[i + 1, i]], x[[i + 1, i]])
        angles.append(np.arctan2(at, 1.0 - stations[k]))
    assert np.degrees(np.mean(angles)) == pytest.approx(np.degrees(shock), abs=0.7)


@pytest.mark.slow
def test_slow_flow_over_a_sphere_follows_potential_theory():
    """cp = 1 - 9/4 sin^2 ahead of the widest point. Behind it numerical losses keep the pressure from
    recovering, which potential flow does and air does not."""
    mach = 0.2
    mesh = sphere()
    _, level, cp, _ = steady(mesh, mach, stretched_edges(mesh, 1 / 16, 8.0, multiple=8, symmetric=True), 40)
    size = np.linalg.norm(level.area, axis=1)
    cosine = level.point[:, 2] / np.linalg.norm(level.point, axis=1)
    exact = 1 - 2.25 * (1 - cosine**2)
    for low, high in ((0.9, 1.0), (0.6, 0.9), (0.25, 0.6)):
        band = (cosine > low) & (cosine <= high)
        assert np.average(cp[band], weights=size[band]) == pytest.approx(np.average(exact[band], weights=size[band]), abs=0.16)
