"""Operations on bare triangles, against closed forms and against trimesh."""

import numpy as np
import pytest
import trimesh

import plain_meshes as pm
from ember_sim.cad import triangles as tri

TILT = trimesh.transformations.rotation_matrix(0.8, [0.3, -0.5, 0.7])[:3, :3]


def test_solid_properties_of_a_tilted_box():
    v, f = pm.box(2.0, 3.0, 5.0)
    volume, centre, inertia = tri.solid_properties(v @ TILT.T + [100.0, -40.0, 7.0], f)
    assert volume == pytest.approx(30.0)
    np.testing.assert_allclose(centre, [100.0, -40.0, 7.0], atol=1e-12)
    np.testing.assert_allclose(TILT.T @ inertia @ TILT, np.diag([9 + 25, 4 + 25, 4 + 9]) / 12, atol=1e-12)


def test_solid_properties_agree_with_trimesh():
    m = trimesh.convex.convex_hull(np.random.default_rng(3).normal(size=(40, 3)) + 5.0)
    volume, centre, inertia = tri.solid_properties(np.asarray(m.vertices), np.asarray(m.faces))
    assert volume == pytest.approx(m.volume)
    np.testing.assert_allclose(centre, m.center_mass, rtol=1e-12)
    np.testing.assert_allclose(inertia * volume, m.moment_inertia, atol=1e-11)


def test_solid_properties_of_an_inside_out_surface_have_a_negative_volume():
    v, f = pm.box(1.0, 1.0, 1.0)
    volume, _, inertia = tri.solid_properties(v, f[:, ::-1])
    assert volume == pytest.approx(-1.0) and inertia[0, 0] == pytest.approx(1 / 6)


def test_sheet_properties_of_a_rectangle():
    v = np.array([[0, 0, 0], [2, 0, 0], [2, 6, 0], [0, 6, 0]], float)
    area, centre, inertia = tri.sheet_properties(v, np.array([[0, 1, 2], [0, 2, 3]]))
    assert area == pytest.approx(12.0)
    np.testing.assert_allclose(centre, [1, 3, 0], atol=1e-12)
    np.testing.assert_allclose(inertia, np.diag([36, 4, 40]) / 12, atol=1e-12)


def test_open_edges_and_bodies():
    v, f = pm.joined([pm.box(1, 1, 1), pm.box(1, 1, 1)])
    v[8:] += [1.0, 1.0, 0.0]                        # the cubes now share one upright edge
    v, f = tri.weld(v, f)
    assert len(v) == 14 and tri.is_closed(f)
    label = tri.bodies(v, f)
    assert label.max() == 1 and np.bincount(label).tolist() == [12, 12]
    assert len(tri.open_edges(f[1:])) == 3 and not tri.is_closed(f[1:])


def test_consistent_winding():
    m = trimesh.creation.icosphere(subdivisions=3)
    v, f = pm.joined([(np.asarray(m.vertices), np.asarray(m.faces)), (np.asarray(m.vertices) + 3.0, np.asarray(m.faces))])
    turned = np.random.default_rng(0).random(len(f)) < 0.3
    mixed = np.where(turned[:, None], f[:, ::-1], f)
    np.testing.assert_array_equal(tri.consistent_winding(mixed), f)
    np.testing.assert_array_equal(tri.consistent_winding(f), f)
    strip = np.array([[i, i + 1, i + 2] if i % 2 else [i + 1, i, i + 2] for i in range(7)])
    moebius = np.vstack([strip, [[0, 8, 7], [0, 1, 8]]])            # has one side only, so there is no right answer
    assert sorted(map(sorted, tri.consistent_winding(moebius).tolist())) == sorted(map(sorted, moebius.tolist()))


def test_encloses():
    v, f = pm.lathe(np.array([0.0, 4.0]), np.array([1.0, 1.0]))
    assert tri.encloses(v, f, np.array([0.5, 0.3, 3.9])) and not tri.encloses(v, f, np.array([0.5, 0.3, 4.1]))


def test_missing_triangles_are_filled_but_the_end_of_a_tube_is_not():
    m = trimesh.creation.icosphere(subdivisions=3)
    v, f, filled = tri.fill_small_holes(np.asarray(m.vertices), np.delete(np.asarray(m.faces), [10, 500], axis=0))
    assert filled == 2 and tri.is_closed(f)
    assert tri.solid_properties(v, f)[0] == pytest.approx(m.volume, rel=1e-4)
    v, f = pm.lathe(np.array([0.0, 4.0]), np.array([1.0, 1.0]))
    wall = f[np.ptp(v[f][:, :, 2], axis=1) > 0]
    assert tri.fill_small_holes(v, wall)[2] == 0


def test_radial_outline_of_a_cone_with_a_fin():
    v, f = pm.joined([pm.lathe(np.array([0.0, 10.0]), np.array([4.0, 2.0]), 720), pm.box(20.0, 1.0, 2.0)])
    rho = tri.radial_outline(v, f, np.array([0.5, 5.0, 11.0]), 360)
    angle = np.radians(np.arange(360) + 0.5)
    np.testing.assert_allclose(rho[1], 3.0, rtol=2e-5)
    assert (rho[2] == 0.0).all()
    ahead = np.abs(np.tan(angle)) < 0.049             # rays through the end faces of the box at x = +-10
    np.testing.assert_allclose(rho[0, ahead], 10.0 / np.abs(np.cos(angle[ahead])))
    np.testing.assert_allclose(rho[0, 60:120], 3.9, rtol=2e-5)
