"""What is left of the cells around a body, and that thin fins do not leak."""

import numpy as np
import pytest
from cfd_shapes import finned_rocket, sphere

from ember_sim.aero.cfd.cutcell import cut_cells
from ember_sim.aero.cfd.voxel import Grid, outer_region
from ember_sim.geometry.mesh import skin_mesh


def test_sphere_has_its_volume_area_and_directions():
    h, n = 1 / 16, 22
    grid = Grid.uniform(np.array([-0.68, -0.69, -0.66]), h, (n, n, n))
    cut = cut_cells(sphere(), grid)
    size = np.linalg.norm(cut.area, axis=1)
    assert (1 - cut.volume).sum() * h**3 == pytest.approx(np.pi / 6, rel=3e-3)
    assert size.sum() == pytest.approx(np.pi, rel=5e-3)
    np.testing.assert_allclose(cut.area.sum(0), 0.0, atol=1e-12)
    inward = -cut.point / np.linalg.norm(cut.point, axis=1, keepdims=True)
    off = np.degrees(np.arccos(np.clip((inward * cut.area).sum(1) / size, -1, 1)))
    assert np.average(off, weights=size) < 0.5
    np.testing.assert_allclose(np.linalg.norm(cut.point, axis=1), 0.5, atol=0.3 * h)
    # The curvature of a sphere is that of a circle in every direction along it.
    v = np.cross(inward, [0.3, 0.5, 0.8])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    bend = np.einsum("ni,nij,nj->n", v, cut.bending, v)
    centre = grid.points(cut.cell) + cut.offset[(slice(None), *cut.cell.T)].T
    height = np.linalg.norm(centre, axis=1) - 0.5
    assert np.average(bend, weights=size) == pytest.approx(2.0 * np.average(height, weights=size), rel=0.1)


def test_small_cells_join_a_fuller_one():
    grid = Grid.uniform(np.array([-0.68, -0.69, -0.66]), 1 / 16, (22, 22, 22))
    cut = cut_cells(sphere(), grid)
    share = lambda c: cut.volume[tuple(c.T)]  # noqa: E731
    assert len(cut.small) > 100
    assert (share(cut.small) < 0.5).all() and (share(cut.host) >= 0.5).all()
    assert not {tuple(c) for c in cut.cell.tolist()} & {tuple(c) for c in cut.small.tolist()}, "their walls belong to the hosts"


@pytest.mark.parametrize("rotation", [0.0, 0.2, np.pi / 6, np.pi / 4])
@pytest.mark.parametrize("thickness", [0.004, 0.05, 0.11])
def test_no_path_leads_through_a_fin(rotation, thickness):
    """With the way around its edges blocked, a fin must separate the air on its two sides."""
    g = finned_rocket(fins=4, rotation=rotation, thickness=thickness, body=2.0)
    h, n = 1 / 12, 34
    grid = Grid.uniform(np.array([-n * h / 2, -n * h / 2, -0.2]), h, (n, n, 15))
    cut = cut_cells(skin_mesh(g), grid)
    x, y, z = np.stack(np.meshgrid(*grid.centres, indexing="ij")) + cut.offset     # centres of the air
    r, angle = np.hypot(x, y), np.mod(np.arctan2(y, x) - rotation, np.pi / 2)
    sector = (cut.volume > 0) & (r < 1.05) & (z > 0.15) & (z < 0.65)           # inside of the tip, between the edges
    left, right = sector & (angle < 0.5), sector & (angle > np.pi / 2 - 0.5)
    passable = [np.take(o, range(1, grid.shape[a]), a) > 0 for a, o in enumerate(cut.open)]
    region = outer_region(sector & (left | right), passable)                    # the largest connected part
    assert region.any()
    fin = np.floor((np.arctan2(y, x) - rotation + np.pi / 4) / (np.pi / 2)) % 4  # nearest fin
    touched = {(int(f), bool(side)) for f, side in zip(fin[region], left[region])}
    assert len(touched) == 1, f"air passes through fin {touched}"


def test_walls_of_a_fin_have_its_direction():
    """Fins at 45 degrees run through the corners of cells; the wall must still be a plane."""
    g = finned_rocket(rotation=np.pi / 4, thickness=0.05, body=2.0)
    grid = Grid.uniform(np.array([-2.0, -2.0, -0.2]), 1 / 12, (48, 48, 24))
    cut = cut_cells(skin_mesh(g), grid)
    r = np.hypot(*cut.point[:, :2].T)
    side = (r > 0.7) & (r < 1.1) & (cut.point[:, 2] > 0.15) & (cut.point[:, 2] < 0.6)
    area = cut.area[side]
    normal = area / np.linalg.norm(area, axis=1, keepdims=True)
    np.testing.assert_allclose(np.abs(normal), np.tile([np.sqrt(0.5), np.sqrt(0.5), 0.0], (len(area), 1)), atol=0.05)
