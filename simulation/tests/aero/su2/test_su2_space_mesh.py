"""Meshes in three dimensions: a closed skin of the right shape, prisms that do not fold, tetrahedra that fill the rest."""

import dataclasses

import numpy as np
import pytest
from su2_shapes import body, cone_cylinder, fin_set, spheroid

from ember_sim.aero.su2.case import flow_axes
from ember_sim.aero.su2.meridian import BASE, FAR, STING, Layers
from ember_sim.aero.su2.prisms import grid_lines
from ember_sim.aero.su2.space import SYMMETRY, space_mesh
from ember_sim.aero.su2.surface import seam, skin_surface, symmetric
from ember_sim.geometry import skin_mesh
from ember_sim.geometry.fins import half_thickness

FINNED = cone_cylinder(12.0, tube=0.2, fins=[fin_set(4)])
COARSE = 0.35


def corners(points, cells):
    return points[cells].transpose(1, 0, 2)


def skin_volume(s) -> float:
    """Divergence theorem. The missing cap of a half model lies in y = 0, where y n_y vanishes."""
    a, b, c = corners(s.points, s.triangles)
    normal = 0.5 * np.cross(b - a, c - a)
    return float((normal[:, 1] * (a + b + c)[:, 1] / 3).sum())


def quality(s) -> np.ndarray:
    """1 for an equilateral triangle, 0 for a flat one."""
    a, b, c = corners(s.points, s.triangles)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return 4 * np.sqrt(3) * area / sum(((p - q) ** 2).sum(1) for p, q in ((a, b), (b, c), (c, a)))


def tetrahedron_volumes(p, t):
    a, b, c, d = corners(p, t)
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


def prism_volumes(p, w):
    """Three tetrahedra per prism; all have the same sign when it is not folded."""
    parts = np.stack([tetrahedron_volumes(p, w[:, k]) for k in ([0, 1, 2, 3], [1, 2, 4, 3], [2, 4, 3, 5])])
    return parts * [[1], [-1], [-1]] * np.sign(parts[0].sum())


def test_half_skin_of_a_cone_cylinder():
    g = cone_cylinder(12.0, tube=0.35)
    s = skin_surface(g, 0.0, True)
    nose = 0.05 / np.tan(np.radians(12.0))
    exact = 0.5 * np.pi * 0.05**2 * (nose / 3 + 0.35)
    assert skin_volume(s) == pytest.approx(exact, rel=0.01), "outward normals and the right size"
    assert (s.points[:, 1] >= 0.0).all()
    names = {s.titles[i] for i in np.unique(s.patch)}
    assert names == {"nose", "tube", BASE}
    base = s.points[np.unique(s.triangles[s.patch == s.markers.index(BASE)])]
    np.testing.assert_allclose(base[:, 0], g.length, atol=1e-9)


def test_fins_stand_where_the_vehicle_has_them():
    s = skin_surface(FINNED, 0.0, False, refine=COARSE)
    fins = s.points[np.unique(s.triangles[s.patch == s.titles.index("fins")])]
    radius = np.hypot(fins[:, 1], fins[:, 2])
    assert radius.max() == pytest.approx(0.05 + 0.06, abs=1e-4)
    f = FINNED.fins[0]
    station = FINNED.length - fins[:, 0]
    assert station.max() == pytest.approx(f.z_root_le, abs=1e-3) and station.min() == pytest.approx(f.z_root_le - f.root_chord, abs=1e-3)
    tips = fins[radius > 0.109]
    turns = np.unique(np.round(np.degrees(np.arctan2(tips[:, 2], tips[:, 1])) / 90.0)) % 4
    assert len(np.unique(turns)) == 4
    a, b, c = corners(s.points, s.triangles[s.patch == s.titles.index("fins")])
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    planform, edge = 0.06 * 0.075, np.hypot(0.04, 0.06) + 0.05 + np.hypot(0.01, 0.06)
    assert area == pytest.approx(4 * (2 * planform + 0.004 * edge), rel=0.015)


@pytest.mark.parametrize("section", ["double_wedge", *(pytest.param(s, marks=pytest.mark.slow) for s in ("square", "rounded", "airfoil"))])
def test_fin_sections(section):
    """Thickness of the fin that lies in the symmetry plane, at half span and along its chord."""
    g = cone_cylinder(12.0, tube=0.2, fins=[fin_set(3, section=section, thickness=0.006)])
    f = g.fins[0]
    s = skin_surface(g, 0.0, True, refine=0.9 if section == "rounded" else 0.5)     # coarse triangles cannot show a round edge
    p = s.points[np.unique(s.triangles[s.patch == s.titles.index("fins")])]
    middle = np.abs(-p[:, 2] - 0.08) < 0.012                    # the fin at roll angle 0 is on the side z < 0 of the flow axes
    p = p[middle & (p[:, 1] < 0.01)]
    span = -p[:, 2] - 0.05
    leading = g.length - f.z_root_le + f.sweep * span / f.span
    chord = f.root_chord + (f.tip_chord - f.root_chord) * span / f.span
    u = (p[:, 0] - leading) / chord
    side = (u > 0.1) & (u < 0.9)
    expected = half_thickness(f, u * chord, span, 0.0 * u, chord)
    np.testing.assert_allclose(p[side, 1], expected[side], atol=3e-4, err_msg="or a little more where a knife edge was made blunt")
    assert side.sum() > 10 and p[:, 1].max() < 0.003 + 1e-9


LAYOUTS = {
    "flush, trailing edge swept forward": {"tip": 0.04, "sweep": 0.02},
    "flush, trailing edge swept back": {"sweep": 0.05},
    "flush, canted": {"cant": 0.09},
    "root longer than the tube": {"z_le": 0.07},
    "pointed, round edges": {"tip": 0.0, "section": "rounded"},
    "knife edges": {"section": "airfoil"},
}


@pytest.mark.parametrize("layout", [pytest.param(k, marks=[] if "forward" in k else pytest.mark.slow) for k in LAYOUTS])
def test_fins_join_the_body_cleanly(layout):
    """No slivers, nothing that comes out of the base, and layers of cells can grow everywhere."""
    shape = {"root": 0.08, "tip": 0.05, "span": 0.05, "sweep": 0.03, "thickness": 0.003, "z_le": 0.08} | LAYOUTS[layout]
    g = cone_cylinder(12.0, tube=0.12, fins=[fin_set(4, **shape)])
    half = symmetric(g, 0.0)
    s = skin_surface(g, 0.0, half, refine=COARSE)
    assert quality(s).min() > (0.05 if layout == "knife edges" else 0.2)     # an edge of 0.3 mm among triangles of 3 mm
    middle = s.points[s.triangles].mean(1)
    behind = (middle[:, 0] > g.length + 1e-6) & (np.hypot(middle[:, 1], middle[:, 2]) < 0.045)
    assert not behind.any()
    rim = half & (s.points[:, 1] == 0.0)
    lines = grid_lines(s.points, s.triangles, np.full(len(s.points), 1e-3), Layers(1e-5, 1.3, 0.008), rim)
    assert lines.levels[:, -1].min() > 1e-4


@pytest.mark.parametrize("count, phi, rotation", [(3, 0.4, 0.0), (4, 2.0, 0.3), (1, -1.0, 0.0), (6, 5.0, -2.0)])
def test_seam_of_the_body_keeps_away_from_fins(count, phi, rotation):
    g = cone_cylinder(12.0, fins=[fin_set(count, rotation=rotation)])
    at = seam(g, phi)
    roll = rotation + 2.0 * np.pi * np.arange(count) / count
    fins = np.column_stack([np.cos(roll), np.sin(roll), np.zeros(count)]) @ flow_axes(phi)
    nearest = np.arccos(np.clip(fins @ [0.0, -np.sin(at), np.cos(at)], -1.0, 1.0)).min()
    assert nearest == pytest.approx(np.pi / count, abs=1e-6)


def test_mirror_planes():
    three = cone_cylinder(12.0, fins=[fin_set(3)])
    assert symmetric(three, 0.0) and symmetric(three, np.pi) and symmetric(three, np.pi / 3)
    assert not symmetric(three, np.pi / 2)
    assert symmetric(FINNED, np.pi / 4) and not symmetric(FINNED, 0.3)
    assert not symmetric(cone_cylinder(12.0, fins=[fin_set(4, cant=0.02)]), 0.0)
    assert symmetric(cone_cylinder(12.0), 1.234)
    for g, plane, other in ((three, 0.0, np.pi / 2), (FINNED, np.pi / 4, 0.3), (cone_cylinder(12.0, fins=[fin_set(6)]), np.pi / 6, 0.2)):
        exact = dataclasses.replace(g, mesh=skin_mesh(g))
        assert symmetric(exact, plane) and not symmetric(exact, other)
        unrecognised = dataclasses.replace(exact, fins=[])
        assert symmetric(unrecognised, plane) and not symmetric(unrecognised, other), "the same from triangles alone"


@pytest.mark.parametrize("half", [True, pytest.param(False, marks=pytest.mark.slow)])
def test_prisms_and_tetrahedra_fill_the_air(half):
    phi = 0.0 if half else 0.3
    skin = skin_surface(FINNED, phi, half, refine=COARSE)
    layers = Layers(1e-5, 1.3, 0.008)
    m = space_mesh(skin, FINNED.length, half, layers, refine=COARSE)
    prisms, tetrahedra = m.cells
    assert prism_volumes(m.points, prisms).min() > 0.0
    volumes = np.abs(tetrahedron_volumes(m.points, tetrahedra))
    assert volumes.min() > 0.0
    a, b, c = corners(m.points, m.markers[FAR][0])
    centre = np.array([0.5 * FINNED.length, 0.0, 0.0])
    whole = np.abs(np.einsum("ij,ij->i", np.cross(b - centre, c - centre), a - centre)).sum() / 6.0
    total = volumes.sum() + np.abs(prism_volumes(m.points, prisms)).sum()
    assert total == pytest.approx(whole - skin_volume(skin), rel=1e-9)
    # The first cell has the requested height, in corners as well.
    n = len(skin.points)
    first = np.linalg.norm(m.points[n:2 * n] - m.points[:n], axis=1)
    np.testing.assert_allclose(first, layers.first, rtol=0.01)
    if half:
        plane = m.points[np.concatenate([f.ravel() for f in m.markers[SYMMETRY]])]
        assert (plane[:, 1] == 0.0).all() and [f.shape[1] for f in m.markers[SYMMETRY]] == [3, 4]
    else:
        assert SYMMETRY not in m.markers


def test_air_is_meshed_from_the_skin_without_layers():
    skin = skin_surface(FINNED, 0.0, True, refine=COARSE, inviscid=True)
    m = space_mesh(skin, FINNED.length, True, refine=COARSE)
    assert len(m.cells) == 1 and STING in m.markers and BASE not in m.markers
    assert set(m.titles.values()) == {"nose", "tube", "fins", STING}
    # The fin in the symmetry plane has a sharp trailing edge now.
    f = FINNED.fins[0]
    fins = skin.points[np.unique(skin.triangles[skin.patch == skin.titles.index("fins")])]
    trailing = fins[(np.abs(fins[:, 0] - (FINNED.length - f.z_root_le + f.root_chord)) < 1e-6) & (fins[:, 1] < 0.01)]
    assert len(trailing) > 1 and trailing[:, 1].max() < 1e-9


@pytest.mark.parametrize("inviscid", [False, True])
def test_exact_skin_is_remeshed(inviscid):
    """A skin made of triangles only, as from a CAD file: same shape, better triangles, groups kept, and air around it."""
    g = cone_cylinder(12.0, tube=0.2)
    exact = dataclasses.replace(g, mesh=skin_mesh(g, n_theta=96))
    s = skin_surface(exact, 0.0, True, refine=0.7, inviscid=inviscid)
    assert np.quantile(quality(s), 0.01) > 0.4
    nose = 0.05 / np.tan(np.radians(12.0))
    if not inviscid:
        assert skin_volume(s) == pytest.approx(0.5 * np.pi * 0.05**2 * (nose / 3 + 0.2), rel=0.02)     # coarse, so a little thinner
    middle = s.points[s.triangles].mean(1)
    for name, start, stop in (("nose", 0.01, nose - 0.01), ("tube", nose + 0.01, g.length - 0.01)):
        inside = (middle[:, 0] > start) & (middle[:, 0] < stop)
        assert {s.titles[i] for i in np.unique(s.patch[inside])} == {name}
    m = space_mesh(s, g.length, True, None if inviscid else Layers(2e-5, 1.3, 0.006), refine=0.7)
    assert (STING in m.markers) is inviscid and (BASE in m.markers) is not inviscid
    if not inviscid:
        assert prism_volumes(m.points, m.cells[0]).min() > 0.0


def test_exact_skin_with_fins():
    """The fins of a CAD model stay as they are."""
    s = skin_surface(dataclasses.replace(FINNED, mesh=skin_mesh(FINNED)), 0.0, True, refine=0.5)
    a, b, c = corners(s.points, s.triangles[s.patch == s.titles.index("fins")])
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    planform, edge = 0.06 * 0.075, np.hypot(0.04, 0.06) + 0.05 + np.hypot(0.01, 0.06)
    assert 2.0 * area == pytest.approx(4 * (2 * planform + 0.004 * edge), rel=0.02)
    assert quality(s).min() > 0.1


def test_pointed_and_closed_bodies():
    for g in (spheroid(0.4, 0.1), body(([0.0, 0.2, 0.5, 0.7], [0.0, 0.05, 0.05, 0.0]))):
        m = space_mesh(skin_surface(g, 0.0, True, refine=COARSE), g.length, True, Layers(2e-5, 1.3, 0.006), refine=COARSE)
        assert BASE not in m.markers and prism_volumes(m.points, m.cells[0]).min() > 0.0
