"""The lattice Boltzmann solver against exact viscous flows and measured drag."""

import numpy as np
import pytest
import torch
from cfd_shapes import box, joined, sphere

from ember_sim.aero.cfd import CfdCase, run_cfd
from ember_sim.aero.cfd.lbm import GHOST, STEPS, WEIGHTS, Box, NestedFlow, Walls, _edge_on
from ember_sim.aero.cfd.voxel import Grid, immerse
from ember_sim.aero.lifting_surface import subsonic
from ember_sim.geometry.model import TriMesh

F64 = torch.float64
INNER = (slice(GHOST, -GHOST),) * 3


def wrap(f: torch.Tensor, *axes: int) -> None:
    """Fills the ghost layers of a box that repeats itself along ``axes``."""
    for d in axes:
        n = f.shape[d + 1] - 2 * GHOST
        inner = torch.arange(-GHOST, 0) % n + GHOST, torch.arange(GHOST) % n + GHOST
        f.narrow(d + 1, 0, GHOST).copy_(f.index_select(d + 1, inner[0]))
        f.narrow(d + 1, n + GHOST, GHOST).copy_(f.index_select(d + 1, inner[1]))


def filled(shape: tuple[int, int, int], viscosity: float, rho: np.ndarray, u: np.ndarray) -> Box:
    box_ = Box(tuple(n + 2 * GHOST for n in shape), viscosity, dtype=F64)
    state = [torch.as_tensor(np.broadcast_to(q, shape).copy().reshape(-1), dtype=F64) for q in (rho, *u)]
    box_.f[(slice(None), *INNER)] = box_.equilibrium(state[0], tuple(state[1:])).reshape(27, *shape)
    return box_


def test_lattice_is_isotropic():
    """Moments of the weights up to the fourth, which the Navier-Stokes equations rely on."""
    c, w, e = STEPS.astype(float), WEIGHTS, np.eye(3)
    np.testing.assert_allclose(w @ c, 0, atol=1e-15)
    np.testing.assert_allclose(np.einsum("i,ia,ib->ab", w, c, c), e / 3, atol=1e-15)
    fourth = np.einsum("ab,cd->abcd", e, e) + np.einsum("ac,bd->abcd", e, e) + np.einsum("ad,bc->abcd", e, e)
    np.testing.assert_allclose(np.einsum("i,ia,ib,ic,id->abcd", w, c, c, c, c), fourth / 9, atol=1e-15)


def vortices(n: int) -> tuple[float, float]:
    """Error of the velocity in decaying Taylor-Green vortices, and of the viscosity seen in the decay."""
    speed, viscosity, k = 0.8 / n, 0.05, 2 * np.pi / n
    x, y = np.meshgrid(k * (np.arange(n) + 0.5), k * (np.arange(n) + 0.5), indexing="ij")
    u = speed * np.stack([np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y), 0 * x])[..., None]
    box_ = filled((n, n, 1), viscosity, (1 + 0.75 * speed**2 * (np.cos(2 * x) + np.cos(2 * y)))[..., None], u)
    steps = round(0.35 / (viscosity * k**2))
    for _ in range(steps):
        wrap(box_.f, 0, 1, 2)
        box_.stream()
        box_.collide()
    now = box_.density_and_velocity()[1][(slice(None), *INNER)].numpy()
    exact = u * np.exp(-2 * viscosity * k**2 * steps)
    left = (now * u).sum() / (u * u).sum()
    return np.linalg.norm(now - exact) / np.linalg.norm(exact), -np.log(left) / (2 * k**2 * steps) / viscosity - 1


def test_taylor_green_vortices_decay_with_second_order_accuracy():
    (coarse, _), (fine, viscosity) = vortices(16), vortices(32)
    assert fine < 0.006
    assert np.log2(coarse / fine) == pytest.approx(2.0, abs=0.15)
    assert abs(viscosity) < 0.01


def between_plates(gap: float, offset: float) -> float:
    """Error of the velocity in air that comes to rest between two plates, u = sin(pi y / H) exp(-nu (pi / H)^2 t).

    The plates are ``gap`` cells apart and stand anywhere between cell centres.
    """
    speed, viscosity, far = 0.8 / gap, 0.05, 50.0
    n = int(gap + offset) + 3
    grid = Grid.uniform(np.full(3, -float(GHOST)), 1.0, (1 + 2 * GHOST, n + 2 * GHOST, 1 + 2 * GHOST))
    plates = joined(box([-far, -far, -far], [far, offset, far]), box([-far, offset + gap, -far], [far, far, far]))
    walls = Walls(plates, grid, slip=False, dtype=F64)
    y = (grid.centres[1][GHOST:-GHOST] - offset) / gap
    air = (y > 0) & (y < 1)
    shape = np.where(air, np.sin(np.pi * np.clip(y, 0, 1)), 0.0)[:, None]
    box_ = filled((1, n, 1), viscosity, np.ones((1, n, 1)), np.stack([speed * shape[None], 0 * shape[None], 0 * shape[None]]))
    steps = round(0.3 * gap**2 / viscosity / np.pi**2)
    for _ in range(steps):
        wrap(box_.f, 0, 2)
        box_.stream(walls)
        box_.collide()
    now = box_.density_and_velocity()[1][(0, *INNER)].numpy()[0, :, 0]
    exact = speed * shape[:, 0] * np.exp(-viscosity * (np.pi / gap) ** 2 * steps)
    return np.linalg.norm((now - exact)[air]) / np.linalg.norm(exact[air])


@pytest.mark.parametrize("offset", [0.2, 0.5, 0.85])
def test_walls_between_cell_centres_are_second_order_accurate(offset):
    coarse, fine = between_plates(8.0, offset), between_plates(16.0, offset)
    assert fine < 0.005
    assert np.log2(coarse / fine) > 1.8


def test_air_at_rest_stays_at_rest_on_nested_grids():
    flow = NestedFlow(sphere(), 1 / 8, [np.full(6, 0.4), np.full(6, 1.5)], 0.0, np.array([0.0, 0.0, -1.0]), 0.02, symmetric=True, slip=False, dtype=F64)
    for _ in range(5):
        flow.advance()
    for box_ in flow.boxes:
        rho, u = box_.density_and_velocity()
        assert (rho - 1).abs().max() < 1e-13 and u.abs().max() < 1e-13
    assert flow.walls.pressure().abs().max() < 1e-12


def test_pieces_of_wall_add_up_to_the_surface():
    h = 1 / 12
    walls = Walls(sphere(), Grid.uniform(np.array([-0.77, -0.78, -0.79]), h, (19, 19, 19)), slip=False)
    assert np.linalg.norm(walls.area, axis=1).sum() * h**2 == pytest.approx(np.pi, rel=0.02)
    np.testing.assert_allclose(walls.area.sum(0) * h**2, 0.0, atol=0.02)


def turned(mesh: TriMesh, angle: float) -> TriMesh:
    c, s = np.cos(angle), np.sin(angle)
    return TriMesh(mesh.vertices @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]), mesh.faces)


@pytest.mark.parametrize("angle", [0.0, np.pi / 6, np.pi / 4])
@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_edges_of_thin_plates_are_told_from_their_faces(angle, offset):
    """However the plate lies between the cells: some have their centre in it, others are only parted by it."""
    h = 0.1
    grid = Grid.uniform(np.full(3, (offset - 8.0) * h), h, (16, 16, 24))
    solid, links = immerse(turned(box([-0.03, -0.5, 0.0], [0.03, 0.5, 1.0]), angle), grid, STEPS[(STEPS != 0).any(1)])
    i = np.flatnonzero((STEPS != 0).any(1))[links.direction]
    edge, across = _edge_on(solid, links, i), np.abs(links.normal @ [np.cos(angle), np.sin(angle), 0.0]) > 0.9
    assert edge[~across].mean() > 0.95 and np.count_nonzero(~across) > 100
    inner = across & (links.point[:, 2] > 2 * h) & (links.point[:, 2] < 1.0 - 2 * h) & (np.hypot(*links.point[:, :2].T) < 0.5 - 2 * h)
    assert not edge[inner].any() and np.count_nonzero(inner) > 500


def test_thick_bodies_have_no_edges():
    grid = Grid.uniform(np.full(3, -0.65), 0.1, (13, 13, 13))
    for body in (sphere(), box([-0.38] * 3, [0.42] * 3)):
        solid, links = immerse(body, grid, STEPS[(STEPS != 0).any(1)])
        assert not _edge_on(solid, links, np.flatnonzero((STEPS != 0).any(1))[links.direction]).any()


def test_a_wing_thinner_than_a_cell_lifts_as_theory_says():
    """A rectangular plate of aspect ratio 2, a third of a cell thick, against lifting-surface theory. Edges that stop the air
    like a wall across the whole cell cost a third of the lift and push its centre to the leading edge."""
    theory = subsonic(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), 0.17, 0.0)
    case = CfdCase(0.17, np.radians(4.0), cells_per_diameter=8, solver="lbm", reference_diameter=1.0, reynolds=3e5, far=6.0)
    s = run_cfd(box([-0.02, -1.0, 0.0], [0.02, 1.0, 1.0]), case)
    assert s.cn * 0.125 * np.pi / np.sin(s.alpha) == pytest.approx(theory.area, rel=0.1)
    assert 1.0 - s.cm / s.cn == pytest.approx(theory.x, abs=0.08)


def test_nested_grids_carry_a_vortex_across_their_borders():
    """A vortex as wide as the inner grid keeps its shape. Units are cells and steps of that grid."""
    speed, viscosity, radius = 0.05, 0.04, 10.0
    inner, outer = np.array([12.0, 12, 12, 12, 4, 4]), np.array([36.0, 36, 36, 36, 22, 22])
    speck = box([-1e-3] * 3, [1e-3] * 3)                                        # the solver wants a body
    flow = NestedFlow(speck, 1.0, [inner, outer], 0.0, np.array([0.0, 0.0, -1.0]), viscosity, symmetric=False, slip=True, dtype=F64)

    def vortex(k: int, time: float) -> np.ndarray:
        x, y, _ = np.meshgrid(*flow.grid(k).centres, indexing="ij")
        r2, core = x**2 + y**2, radius**2 + 4 * viscosity * time                # Lamb-Oseen: a Gaussian that spreads by diffusion
        turn = speed * radius * -np.expm1(-r2 / core) / np.maximum(r2, 1e-9)
        return np.stack([-turn * y, turn * x, 0 * x])

    for k, box_ in enumerate(flow.boxes):
        u = [torch.as_tensor(q.reshape(-1), dtype=F64) for q in vortex(k, 0.0)]
        box_.f[:] = box_.equilibrium(torch.ones_like(u[0]), tuple(u)).reshape(box_.f.shape)
        box_._next[:] = box_.f
    calls = 12
    for _ in range(calls):
        flow.advance()
    now = flow.boxes[1].density_and_velocity()[1][(slice(None), *INNER)].numpy()
    exact = vortex(1, calls * flow.steps_per_advance)[(slice(None), *INNER)]
    assert np.linalg.norm(now - exact) / np.linalg.norm(exact) < 0.05


@pytest.mark.slow
@pytest.mark.parametrize("reynolds, cells", [(20.0, 12), (100.0, 16)])
def test_drag_of_a_sphere(reynolds, cells):
    """Clift, Grace and Weber's fit to measurements, 24 / Re (1 + 0.1935 Re^0.6305), good to a few percent.

    The solution is 3 to 6 percent high at these resolutions and falls with the square of the cell size.
    """
    s = run_cfd(sphere(), CfdCase(mach=0.17, reynolds=reynolds, cells_per_diameter=cells, solver="lbm", tolerance=0.01))
    measured = 24 / reynolds * (1 + 0.1935 * reynolds**0.6305)
    assert s.info["converged"]
    assert s.ca == pytest.approx(measured, rel=0.08)
    assert s.ca_parts["friction"] > 0.5 * s.ca, "at low Reynolds number most of the drag is friction"
