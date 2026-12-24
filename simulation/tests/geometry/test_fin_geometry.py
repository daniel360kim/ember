"""Fin outlines and fin mass properties against closed forms, OpenRocket and an independent mesh integrator."""

import numpy as np
import pytest
import trimesh

from ember_sim.geometry.fins import bands, fin_geometry, fin_outline, fin_set_mass, planform
from ember_sim.geometry.mesh import fin_solids
from ember_sim.spec.vehicle import FinSet

RADIUS, RHO = 0.03, 1000.0
SECTIONS = ["square", "rounded", "airfoil", "double_wedge"]
NOTCHED = [(0, 0), (0.02, 0.05), (0.05, 0.02), (0.08, 0.05), (0.1, 0)]


def tube(z):
    return np.full(np.shape(z), RADIUS)


def boat_tail(z):
    """Radius 63.5 mm shrinking to 43.5 mm at z = 0, over 120 mm."""
    z = np.asarray(z, float)
    return np.where(z < -1e-9, 0.0, np.interp(z, [0.0, 0.12], [0.0435, 0.0635]))


def plate(**kw):
    return FinSet(**{**dict(root_chord=0.08, tip_chord=0.08, sweep=0.0, span=0.05, thickness=0.004), **kw})


@pytest.mark.parametrize("count", [1, 2, 3, 4, 7])
def test_rectangular_plates_match_the_textbook(count):
    c, s, t = 0.08, 0.05, 0.004
    item = fin_set_mass(fin_geometry(plate(count=count, rotation_deg=25.0), "f", 0.1, tube), RHO, tube)
    m, out = RHO * c * s * t, RADIUS + s / 2
    assert item.mass == pytest.approx(count * m, rel=1e-12)
    # One fin at roll angle a: own inertia turned by a, plus m out^2 across the arm.
    a = np.radians(25.0) + 2 * np.pi * np.arange(count) / count
    along, across = m * (t**2 + c**2) / 12, m * (s**2 + c**2) / 12
    cg = np.array([np.cos(a).mean(), np.sin(a).mean()]) * out
    xx = (along * np.cos(a) ** 2 + across * np.sin(a) ** 2 + m * (out * np.sin(a) - cg[1]) ** 2).sum()
    zz = (m * (s**2 + t**2) / 12 + m * ((out * np.cos(a) - cg[0]) ** 2 + (out * np.sin(a) - cg[1]) ** 2)).sum()
    np.testing.assert_allclose(item.cg, [*cg, 0.14], atol=1e-15)
    assert item.inertia[0, 0] == pytest.approx(xx, rel=1e-12) and item.inertia[2, 2] == pytest.approx(zz, rel=1e-12)
    if count > 2:
        assert item.inertia[1, 1] == pytest.approx(item.inertia[0, 0], rel=1e-12)
        np.testing.assert_allclose(item.inertia - np.diag(np.diag(item.inertia)), 0.0, atol=1e-12 * item.inertia[0, 0])


def test_roll_inertia_of_a_trapezoid():
    """Integral of (R + y)^2 c(y) for a linear chord, by hand."""
    cr, ct, s, t = 0.1, 0.05, 0.06, 0.003
    area, first, second = (cr + ct) * s / 2, s**2 * (cr + 2 * ct) / 6, s**3 * (cr + 3 * ct) / 12
    item = fin_set_mass(fin_geometry(FinSet(count=4, root_chord=cr, tip_chord=ct, span=s, sweep=0.03, thickness=t), "f", 0.0, tube), RHO, tube)
    assert item.inertia[2, 2] / item.mass == pytest.approx(RADIUS**2 + 2 * RADIUS * first / area + second / area + t**2 / 12, rel=1e-12)


AIRFOIL = 10 * (0.2969 * 2 / 3 - 0.1260 / 2 - 0.3516 / 3 + 0.2843 / 4 - 0.1036 / 5)


@pytest.mark.parametrize("section, fill, middle", [
    ("square", 1.0, 0.5),
    ("rounded", 1.0 - (1.0 - np.pi / 4) * 0.004 / 0.08, 0.5),
    ("airfoil", AIRFOIL, 10 * (0.2969 * 2 / 5 - 0.1260 / 3 - 0.3516 / 4 + 0.2843 / 5 - 0.1036 / 6) / AIRFOIL),
    ("double_wedge", 0.5, 0.5),
])
def test_section_area(section, fill, middle):
    """On a flare, a wedge of the fin is under the surface: as deep as the flare rises up to the ``middle`` of the section's area."""
    plain = 2 * RHO * 0.08 * 0.05 * 0.004 * fill
    item = fin_set_mass(fin_geometry(plate(count=2, section=section), "f", 0.0, tube), RHO, tube)
    assert item.mass == pytest.approx(plain, rel=5e-5)
    flare = lambda z: RADIUS + 0.5 * (0.08 - np.asarray(z, float))  # noqa: E731
    item = fin_set_mass(fin_geometry(plate(count=2, section=section), "f", 0.0, flare), RHO, flare)
    assert item.mass == pytest.approx(plain * (1.0 - 0.5 * 0.08 * middle / 0.05), rel=5e-4)


def test_elliptical_fin():
    item = fin_set_mass(fin_geometry(plate(count=1, shape="elliptical"), "f", 0.0, tube), RHO, tube)
    assert item.mass == pytest.approx(RHO * 0.004 * np.pi * 0.08 * 0.05 / 4, rel=5e-4)
    assert item.cg[0] - RADIUS == pytest.approx(4 * 0.05 / (3 * np.pi), rel=3e-4)
    f = fin_geometry(plate(shape="elliptical"), "f", 0.0, tube)
    assert (f.tip_chord, f.sweep, f.span) == (0.0, pytest.approx(0.04), pytest.approx(0.05))


def test_freeform_outline_is_normalized():
    want = [(0, 0), (0.03, 0.05), (0.06, 0.05), (0.1, 0)]
    shifted = [(x + 0.02, y) for x, y in want]
    for points in (want, shifted, want[::-1], want + want[:1]):
        fin = FinSet(shape="freeform", points=points)
        np.testing.assert_allclose(fin_outline(fin), want, atol=1e-12)
    f = fin_geometry(FinSet(shape="freeform", points=want), "f", 0.2, tube)
    assert (f.root_chord, f.z_root_le, f.tip_chord, f.sweep, f.span) == pytest.approx((0.1, 0.3, 0.03, 0.03, 0.05))
    same = fin_geometry(FinSet(root_chord=0.1, tip_chord=0.03, sweep=0.03, span=0.05), "f", 0.2, tube)
    np.testing.assert_allclose(fin_set_mass(f, RHO, tube).inertia, fin_set_mass(same, RHO, tube).inertia, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("points, problem", [
    ([(0, 0), (0.1, 0.05), (0.02, 0.05), (0.1, 0)], "crosses itself"),
    ([(0, 0), (0.05, 0.05), (0, 0.02)], "root leading edge"),
    ([(0, 0), (0.05, -0.05), (0.1, 0)], "root leading edge"),
])
def test_unusable_outlines_are_refused(points, problem):
    with pytest.raises(ValueError, match=f"'spike'.*{problem}"):
        fin_outline(FinSet(name="spike", shape="freeform", points=points))


def test_fins_under_the_surface_are_refused():
    """The leading edge is flatter than the flare that it stands on."""
    flare = lambda z: RADIUS + np.clip(0.08 - np.asarray(z, float), 0.0, 0.08)  # noqa: E731
    fin = fin_geometry(plate(sweep=0.08, tip_chord=0.02, span=0.03), "stub", 0.0, flare)
    with pytest.raises(ValueError, match="'stub'.*under the surface of the body"):
        fin_set_mass(fin, RHO, flare)


def test_bands_cover_a_notched_outline():
    b = bands(np.array(NOTCHED, float))
    assert len(b) == 3, "one trapezoid below the notch, two beside it"
    y0, y1, le0, te0, le1, te1 = b.T
    area = ((te0 - le0 + te1 - le1) / 2 * (y1 - y0)).sum()
    x, y = np.array(NOTCHED).T
    assert area == pytest.approx(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2, rel=1e-12)


@pytest.mark.parametrize("points", [None, [(0, 0), (0.03, 0.04), (0.07, 0.01), (0.08, 0)], [(0, 0), (0.03, 0.01), (0.05, 0.06), (0.08, 0)]], ids=["ellipse", "trailing edge", "leading edge"])
def test_what_is_inside_a_flare_is_no_part_of_the_fin(points):
    """Edges that run flatter than the body are under its surface. Their area above it is one integral along the root."""
    flare = lambda z: 0.03 + 0.5 * (0.08 - np.asarray(z, float))  # noqa: E731
    fin = fin_geometry(plate(count=1, shape="freeform" if points else "elliptical", points=points), "f", 0.0, flare)
    x = np.linspace(0.0, 0.08, 400_001)
    height = np.interp(x, *fin.outline[: fin.outline[:, 0].argmax() + 1].T) - 0.5 * x
    assert height.min() < -0.004
    assert fin_set_mass(fin, RHO, flare).mass == pytest.approx(RHO * 0.004 * np.trapezoid(np.maximum(height, 0.0), x), rel=2e-3)


@pytest.mark.parametrize("section", SECTIONS)
@pytest.mark.parametrize("kw, surface, z", [
    (dict(count=3, tip_chord=0.03, sweep=0.04), tube, 0.05),
    (dict(count=2, cant_deg=12.0, rotation_deg=30.0, tip_chord=0.03), tube, 0.05),
    (dict(count=4, cant_deg=-5.0, sweep=0.03, tip_chord=0.04), boat_tail, 0.0),
    (dict(count=1, shape="freeform", points=NOTCHED), boat_tail, 0.01),
], ids=["tube", "canted", "boat-tail", "notched"])
def test_mass_properties_match_an_independent_integration_of_the_solid(section, kw, surface, z):
    fin = fin_geometry(plate(section=section, **kw), "f", z, surface)
    item = fin_set_mass(fin, RHO, surface)
    pieces = [trimesh.Trimesh(s.vertices, s.faces, process=False) for s in fin_solids(fin, planform(fin, surface), 0.0016)]
    solid = trimesh.util.concatenate(pieces)
    assert solid.is_watertight
    # Flat facets make a round edge slimmer: 0.2 percent of this thick fin.
    rel = 1e-9 if section == "square" else 2.5e-3
    assert solid.volume * RHO == pytest.approx(item.mass, rel=rel)
    np.testing.assert_allclose(solid.center_mass, item.cg, atol=0.02 * rel)
    np.testing.assert_allclose(solid.moment_inertia * RHO, item.inertia, atol=2 * rel * item.inertia.max())


# OpenRocket 26.11-SNAPSHOT (commit e91a3a2), run as a program: 1000 kg/m^3, 3 mm thick, four fins at the aft end of a
# 127 mm tube, or of a 120 mm long cone from 127 to 87 mm. Mass (kg) and CG aft of the root leading edge (m).
@pytest.mark.parametrize("kw, on_tail, mass, cg", [
    (dict(tip_chord=0.05, sweep=0.03, span=0.06), False, 0.054, 0.0522222222222222),
    (dict(shape="freeform", points=[(0, 0), (0.04, 0.06), (0.08, 0.065), (0.1, 0)]), False, 0.0522, 0.0549425287356322),
    (dict(shape="freeform", points=[(0, 0), (0.04, 0.06), (0.08, 0.065), (0.1, 0)]), True, 0.0602, 0.0556146179401993),
    (dict(shape="freeform", points=[(0, 0), (0.04, 0.06), (0.08, 0.065), (0.1, -0.1 * 0.02 / 0.12)]), True, 0.0602, 0.0556146179401993),
], ids=["trapezoid", "freeform", "on a boat-tail", "outline already follows the boat-tail"])
def test_planform_agrees_with_openrocket(kw, on_tail, mass, cg):
    surface = boat_tail if on_tail else (lambda z: np.full(np.shape(z), 0.0635))
    fin = fin_geometry(FinSet(count=4, root_chord=0.1, thickness=0.003, **kw), "f", 0.0, surface)
    item = fin_set_mass(fin, RHO, surface)
    assert item.mass == pytest.approx(mass, rel=1e-9) and fin.z_root_le - item.cg[2] == pytest.approx(cg, rel=1e-9)
