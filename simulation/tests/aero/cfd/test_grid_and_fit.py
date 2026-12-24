"""Stretched grids, what stands behind a base, the linear fit beside walls, the potential flow a solution
starts from, and sampling for pictures."""

import numpy as np
import pytest
import torch
from cfd_shapes import basic_finner, box, cone, finned_rocket, joined, revolved, sphere

from ember_sim.aero.cfd.cutcell import cut_cells
from ember_sim.aero.cfd.euler import GHOST, EulerLevel, freestream
from ember_sim.aero.cfd.euler_run import flat_ends, with_tails
from ember_sim.aero.cfd.fields import Block, FlowField
from ember_sim.aero.cfd.grids import GROWTH, stretched_edges
from ember_sim.aero.cfd.potential import potential_flow
from ember_sim.aero.cfd.voxel import Grid, inside
from ember_sim.geometry.mesh import skin_mesh


@pytest.mark.parametrize("symmetric, multiple", [(True, 8), (False, 16)])
def test_grid_is_fine_at_the_body_and_reaches_far(symmetric, multiple):
    mesh, h = skin_mesh(finned_rocket()), 1 / 12
    x, y, z = stretched_edges(mesh, h, 15.0, multiple=multiple, symmetric=symmetric)
    for e, low, high in zip((x, y, z), mesh.vertices.min(0), mesh.vertices.max(0)):
        width = np.diff(e)
        assert len(width) % multiple == 0
        assert (width > 0).all() and max((width[1:] / width[:-1]).max(), (width[:-1] / width[1:]).max()) < GROWTH + 1e-6
        assert e[-1] >= high + 15.0 - 1e-9 and (e[0] <= low - 15.0 + 1e-9 or symmetric and e is y)
    np.testing.assert_allclose(x, -x[::-1], atol=1e-9, err_msg="as symmetric as the rocket")
    assert y[0] == 0.0 or not symmetric
    middle, width = 0.5 * (z[1:] + z[:-1]), np.diff(z) / h
    longest = lambda at, reach: width[np.abs(middle - at) < reach].max()  # noqa: E731
    assert longest(10.0, 0.05) < 1.25 and longest(1.0, 0.2) < 1.1, "finest at the tip and along the edges of the fins"
    assert longest(8.5, 1.0) < 2.0 < longest(4.5, 1.0) <= 3.0, "longer along the cone, and again along the cylinder"


@pytest.mark.parametrize("shape, expected", [
    (basic_finner, [(0.0, 0.5, 0.0)]),                                                              # the blunt edges of its fins belong to the same face
    (lambda: revolved(np.array([0.0, 2, 2, 6]), np.array([0.3, 0.3, 0.5, 0.5])), [(0.0, 0.3, 0.0)]),        # behind the step stands the rest of the body
    (lambda: joined(box([-1, -1, 0], [1, 1, 5]), box([3, -1, 1], [4, 1, 5])), [(0.0, 1.0, 0.0), (3.5, 0.5, 1.0)]),
    (sphere, []),
])
def test_bases_are_flat_faces_that_look_into_the_open(shape, expected):
    """Position along x, radius and station of the disc that a cylinder will continue."""
    found = [(e.centre[0], e.radius, e.station) for e in flat_ends(shape(), 0.05)]
    np.testing.assert_allclose(np.reshape(found, (-1, 3)), np.reshape(expected, (-1, 3)), atol=2e-3)


def test_a_tail_continues_the_body_but_not_its_fins():
    mesh = basic_finner()
    grid = Grid.uniform(np.array([-2.0, -2.0, -3.0]), 0.1, (40, 40, 40))
    solid = inside(with_tails(mesh, flat_ends(mesh, 0.05), -9.0), grid)
    x, y, z = np.meshgrid(*grid.centres, indexing="ij")
    np.testing.assert_array_equal(solid[z < 0], (np.hypot(x, y) < 0.5)[z < 0])
    np.testing.assert_array_equal(solid[z > 0], inside(mesh, grid)[z > 0])


def level_around(mesh, h: float, mach: float = 0.3) -> tuple:
    grid = Grid(*stretched_edges(mesh, h, 5.0, multiple=1, symmetric=False))
    cut = cut_cells(mesh, grid)
    flow = -np.array([0.6, 0.0, 0.8])
    return EulerLevel(grid, cut, freestream(mach, flow), symmetric=False, second_order=True, device="cpu", dtype=torch.float64), cut, mach * flow


def test_fit_beside_walls_reproduces_a_linear_flow():
    """At all faces and on the wall, wherever the centres of the cut cells may lie."""
    level, cut, _ = level_around(cone(np.radians(20)), 1 / 16)
    slope = np.array([[0.02, 0.05, -0.03], [0.1, -0.2, 0.05], [0.03, 0.1, 0.2], [-0.1, 0.07, 0.1], [0.03, 0.02, 0.04]])
    linear = lambda x: np.array([1.0, 0.1, 0.2, -0.1, 0.7]).reshape(5, *[1] * (x.ndim - 1)) + np.tensordot(slope, x, axes=1)  # noqa: E731
    w = torch.as_tensor(linear(cut.positions(level.grid, GHOST)))
    seen = level._fit.states(w).numpy()
    point = np.concatenate([level._fit.face, np.full((len(cut.point), 3), -1)])
    faces = len(level._fit.face)
    exact = np.empty((5, len(point)))
    for d in range(3):
        mine = np.flatnonzero(level._fit.axis == d)
        i = level._fit.face[mine]
        centre = np.stack([(level.grid.edges if k == d else level.grid.centres)[k][i[:, k]] for k in range(3)]) + cut.middle[d][(slice(None), *i.T)]
        exact[:, mine] = linear(centre)
    exact[:, faces:] = linear(cut.point.T)
    change = np.abs(exact - w.reshape(5, -1)[:, level._fit.cell[level._fit.owner]].numpy()).max()
    error = np.abs(seen - exact)
    assert np.percentile(error[:, :faces], 99) < 0.02 * change
    assert np.median(error[:, faces:]) < 0.05 * change, "the way to the wall leaves the neighbours, whose range limits the fit"


def test_potential_flow_over_a_sphere():
    """The surface speed is 1.5 sin(theta) times that of the stream, theta from the direction it comes from."""
    mesh = sphere()
    level, cut, stream = level_around(mesh, 1 / 16)
    velocity = potential_flow([level], [cut]).numpy()
    speed = np.linalg.norm(velocity, axis=0) / np.linalg.norm(stream)
    assert speed.max() == pytest.approx(1.5, abs=0.06)
    at = cut.positions(level.grid, 0)
    r = np.linalg.norm(at, axis=0)
    near = level.air & (r < 1.5)
    x, u = at[:, near], stream[:, None]
    along = (x * u).sum(0) / r[near] ** 2
    exact = u * (1 + 0.0625 / r[near] ** 3) - 3 * 0.0625 * along * x / r[near] ** 3
    error = np.linalg.norm(velocity[:, near] - exact, axis=0) / np.linalg.norm(stream)
    assert np.sqrt((error**2).mean()) < 0.05


def test_samples_of_a_rotating_flow_have_its_vorticity():
    """Half a field stands for the whole: velocities mirror, vorticity as an axial vector does the opposite."""
    edges = np.linspace(-2, 2, 41)
    grid = Grid(edges, edges[20:], edges)
    x, y, z = np.meshgrid(*grid.centres, indexing="ij")
    spin = np.array([0.0, 0.7, 0.0])                                # symmetric about y = 0: the rotation axis stands on it
    velocity = np.stack([spin[1] * z, 0 * y, -spin[1] * x])
    air = np.hypot(x, z) > 0.3
    out = FlowField([Block(grid, air, velocity, x + y, y)], symmetric=True).sample(np.array([[1.0, 0.5, 0.3], [1.0, -0.5, 0.3], [0.1, 0.5, 0.1], [9.0, 0.0, 0.0]]))
    np.testing.assert_allclose(out["velocity"][:2], [[0.21, 0, -0.7]] * 2, atol=1e-9)
    np.testing.assert_allclose(out["vorticity"][:2], [[0, 1.4, 0]] * 2, atol=1e-9)
    np.testing.assert_allclose(out["cp"][:2, 0], 1.5, atol=1e-9)
    assert np.isnan(out["cp"][2:]).all(), "nothing in the body or beyond the grid"
