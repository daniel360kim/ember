"""Intersections of grid lines with a surface, against geometry that can be worked out."""

import numpy as np
import pytest
from cfd_shapes import box, finned_rocket, joined, sphere

from ember_sim.aero.cfd.cutcell import cut_cells
from ember_sim.aero.cfd.lbm import STEPS
from ember_sim.aero.cfd.voxel import Grid, immerse, is_mirrored
from ember_sim.geometry.mesh import skin_mesh
from ember_sim.geometry.model import TriMesh

MOVING = STEPS[(STEPS != 0).any(1)]
AXES = MOVING[np.abs(MOVING).sum(1) == 1]


def test_steps_meet_a_sphere_where_they_should():
    h, n = 1 / 20, 26
    grid = Grid.uniform(np.array([-0.63, -0.64, -0.66]), h, (n, n, n))
    solid, walls = immerse(sphere(), grid, MOVING)
    centres = np.stack(np.meshgrid(*grid.centres, indexing="ij"), axis=-1)
    np.testing.assert_array_equal(solid, np.linalg.norm(centres, axis=-1) < 0.5 * (1 - 1e-3))

    x, step = grid.points(walls.cell), h * MOVING[walls.direction]
    a, b, c = (step**2).sum(1), 2 * (x * step).sum(1), (x**2).sum(1) - 0.25
    root = b**2 - 4 * a * c
    deep = root > 0.05 * a                                      # leave out grazing steps, which the facets may miss
    exact = (-b - np.sqrt(np.maximum(root, 0))) / (2 * a)
    assert np.abs(walls.fraction - exact)[deep].max() < 0.04    # facets lie up to 0.005 cells inside the sphere
    outward = walls.point / np.linalg.norm(walls.point, axis=1, keepdims=True)
    assert np.degrees(np.arccos(np.clip((outward * walls.normal).sum(1), -1, 1))).max() < 1.0
    assert deep.mean() > 0.95


def test_every_step_into_the_body_is_a_wall():
    grid = Grid.uniform(np.array([-1.4, -1.4, -0.3]), 0.1, (28, 28, 106))
    solid, walls = immerse(skin_mesh(finned_rocket(rotation=0.3)), grid, MOVING)
    wall = {(*c, d) for c, d in zip(map(tuple, walls.cell.tolist()), walls.direction.tolist())}
    for d, step in enumerate(MOVING):
        inner = tuple(slice(1, n - 1) for n in solid.shape)
        ahead = tuple(slice(1 + s, n - 1 + s) for s, n in zip(step, solid.shape))
        entering = np.argwhere(~solid[inner] & solid[ahead]) + 1
        assert all((*c, d) in wall for c in entering.tolist())


def test_a_plate_thinner_than_a_cell_separates_its_sides():
    grid = Grid.uniform(np.zeros(3), 0.1, (10, 10, 10))
    solid, walls = immerse(box([0.46, 0.2, 0.2], [0.48, 0.8, 0.8]), grid, AXES)
    assert not solid.any()
    right = walls[(AXES[walls.direction] == [1, 0, 0]).all(1)]
    left = walls[(AXES[walls.direction] == [-1, 0, 0]).all(1)]
    assert len(right) == len(left) == 36
    np.testing.assert_allclose(right.fraction, 0.1, atol=1e-4)  # from 0.45 to 0.46
    np.testing.assert_allclose(left.fraction, 0.7, atol=1e-4)   # from 0.55 back to 0.48


def test_flat_faces_through_cell_centres_are_harmless():
    grid = Grid.uniform(np.zeros(3), 0.1, (10, 10, 10))
    solid, walls = immerse(box([0.25, 0.25, 0.25], [0.75, 0.75, 0.75]), grid, AXES)
    assert solid.sum() == 125
    assert len(walls) == 6 * 25


def test_closed_cavities_are_not_part_of_the_flow():
    outer, inner = box([0.2] * 3, [0.8] * 3), box([0.35] * 3, [0.65] * 3)
    hollow = joined(outer, TriMesh(inner.vertices, inner.faces[:, ::-1]))
    grid = Grid.uniform(np.zeros(3), 0.1, (10, 10, 10))
    solid, walls = immerse(hollow, grid, AXES)
    assert solid.sum() == 216
    assert len(walls) == 6 * 36


@pytest.mark.parametrize("cut", [lambda mesh, grid: immerse(mesh, grid, AXES), cut_cells])
def test_a_mesh_must_be_closed_and_the_right_way_round(cut):
    m = sphere()
    grid = Grid.uniform(np.array([-0.65] * 3), 0.05, (26, 26, 26))
    for faces in (m.faces[len(m.faces) // 4 :], m.faces[:, ::-1]):
        with pytest.raises(ValueError, match="not a closed surface"):
            cut(TriMesh(m.vertices, faces), grid)


def test_solids_that_overlap_are_one():
    """CAD assemblies often push fins into the body tube without joining them."""
    grid = Grid.uniform(np.zeros(3), 0.1, (10, 10, 10))
    apart, whole = joined(box([0.22, 0.2, 0.2], [0.56, 0.8, 0.8]), box([0.45, 0.2, 0.2], [0.78, 0.8, 0.8])), box([0.22, 0.2, 0.2], [0.78, 0.8, 0.8])
    np.testing.assert_array_equal(immerse(apart, grid, AXES)[0], immerse(whole, grid, AXES)[0])
    a, b = cut_cells(apart, grid), cut_cells(whole, grid)
    np.testing.assert_allclose(a.volume, b.volume, atol=1e-12)
    for p, q in zip(a.open, b.open):
        np.testing.assert_allclose(p, q, atol=1e-12)


@pytest.mark.parametrize("fins, rotation, cant, mirrored", [
    (4, 0.0, 0.0, True), (4, np.pi / 4, 0.0, True), (3, 0.0, 0.0, True), (3, np.pi / 2, 0.0, False), (4, 0.2, 0.0, False), (4, 0.0, 0.05, False),
])
def test_mirror_symmetry_is_seen_from_the_shape(fins, rotation, cant, mirrored):
    assert is_mirrored(skin_mesh(finned_rocket(fins=fins, rotation=rotation, cant=cant)), 1 / 400) == mirrored
