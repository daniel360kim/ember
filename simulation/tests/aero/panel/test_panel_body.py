"""Bodies without fins against exact potential-flow solutions and slender-body theory."""

import numpy as np
import pytest
from panel_shapes import ogive, revolved_mesh, rocket, segment, spheroid

from ember_sim.aero.panel import PanelSystem
from ember_sim.geometry.model import VehicleGeometry


def added_mass(fineness: float) -> np.ndarray:
    """Lamb's inertia coefficients (lateral, lateral, axial) of a prolate spheroid."""
    if fineness < 1.0 + 1e-5:
        return np.full(3, 0.5)
    e = np.sqrt(1 - fineness**-2)
    log = np.log((1 + e) / (1 - e))
    axial = 2 * (1 - e**2) / e**3 * (0.5 * log - e)
    lateral = 1 / e**2 - (1 - e**2) / (2 * e**3) * log
    k_axial, k_lateral = axial / (2 - axial), lateral / (2 - lateral)
    return np.array([k_lateral, k_lateral, k_axial])


def pressure_error(length: float, panels: int, alpha: float) -> float:
    """RMS error of the surface pressure coefficient of a spheroid of unit diameter.

    On an ellipsoid the exact velocity is ``(1 + k_i) U_i`` projected on the tangent plane.
    """
    f = PanelSystem(spheroid(length, 1.0), 0.0, panels).solve(alpha)
    a, b, c = f.mesh.vertices[f.mesh.faces].transpose(1, 0, 2)
    normal = ((a + b + c) / 3 - [0, 0, length / 2]) / np.array([0.5, 0.5, length / 2]) ** 2
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    full = -(1 + added_mass(length)) * [np.sin(alpha), 0.0, np.cos(alpha)]
    exact = 1 - ((full - (normal @ full)[:, None] * normal) ** 2).sum(1)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    # A panel is two triangles with one pressure: compare with the mean of the exact one over both.
    panel = np.r_[0, np.cumsum(np.diff(f.cp) != 0)]
    weight = np.bincount(panel, area)
    error = np.bincount(panel, area * (f.cp - exact)) / weight
    return float(np.sqrt((weight * error**2).sum() / weight.sum()))


@pytest.mark.parametrize("length", [1.0, 4.0])
@pytest.mark.parametrize("degrees", [0.0, 30.0])
def test_spheroid_pressure_converges(length, degrees):
    coarse, fine = (pressure_error(length, n, np.radians(degrees)) for n in (300, 1200))
    assert fine < 0.004
    assert coarse / fine > 2.8, "four times the panels should cut the error by almost four"


def test_closed_body_has_a_moment_but_no_force():
    """D'Alembert's paradox and Munk's moment, 2 (k_lateral - k_axial) * volume * q * sin(a) cos(a)."""
    g = spheroid(4.0, 1.0)
    alpha, k = np.radians(8.0), added_mass(4.0)
    f = PanelSystem(g, 0.0, 1000).solve(alpha, 0.4)
    assert abs(f.cn) < 5e-3 and abs(f.cy) < 1e-3 and abs(f.ca_parts["pressure"]) < 2e-3
    volume = np.pi / 6 * 4.0
    munk = (k[0] - k[2]) * volume * np.sin(2 * alpha) / (g.ref_area * g.ref_diameter)
    assert f.cm - 2.0 * f.cn == pytest.approx(munk, rel=0.01)       # about the centre, z = 2 m


@pytest.mark.parametrize("mach", [0.0, 0.7])
def test_slender_body_normal_force(mach):
    """All of 2 alpha on the base area comes from the nose region; the tube behind carries nothing."""
    g = rocket(radius=0.027, nose=0.32, tube=0.8)
    alpha = np.radians(1.0)
    f = PanelSystem(g, mach, 1200).solve(alpha)
    assert f.cn / alpha == pytest.approx(2.0, rel=0.012)
    a, b, c = f.mesh.vertices[f.mesh.faces].transpose(1, 0, 2)
    push = f.cp * 0.5 * np.cross(b - a, c - a)[:, 0] / g.ref_area
    aft = (a + b + c)[:, 2] / 3 < 0.8 - 4 * g.ref_diameter
    assert push.sum() == pytest.approx(f.cn, rel=0.01)
    assert abs(push[aft].sum() / alpha) < 0.01
    # In the slender limit the centre of pressure is volume / base area ahead of the nose's base.
    # At finite slenderness some of the lift spills over the shoulder, so it sits a little aft.
    x, r = ogive(0.32, 0.027)
    limit = 0.8 + np.trapezoid(r**2, x) / 0.027**2
    assert 0 < limit - f.cm / f.cn * g.ref_diameter < 0.25 * g.ref_diameter


def test_boat_tail_takes_lift_away():
    """Slender-body theory again: the normal force follows the area of the base, 2 S_base / S_ref.

    As behind a nose, a few percent of the change falls behind the corner, here on the wake.
    """
    x, r = ogive(0.3, 0.05)
    body = [segment([0, 0.3], [0.035, 0.05], kind="transition"), segment([0.3, 1.0], [0.05, 0.05]), segment(1.0 + x, r, kind="nose")]
    g = VehicleGeometry(body, [], [], 0.1, 1.3, 0.035)
    alpha = np.radians(1.0)
    assert PanelSystem(g, 0.0, 1500).solve(alpha).cn / alpha == pytest.approx(2 * 0.7**2, abs=0.07)


def test_compressible_pressure_follows_goethert():
    """Pressure at the waist of a spheroid at Mach 0.6 is that of the spheroid thinned by beta, over beta^2."""
    mach, beta = 0.6, 0.8
    s = PanelSystem(spheroid(5.0, 1.0), mach, 1000)
    f = s.solve(0.0)
    waist = np.abs(f.mesh.vertices[f.mesh.faces].mean(1)[:, 2] - 2.5) < 0.2
    speed = 1 + added_mass(5.0 / beta)[2]
    np.testing.assert_allclose(f.cp[waist], (1 - speed**2) / beta**2, rtol=0.03)
    assert abs(f.ca_parts["pressure"]) < 2e-3, "no drag on a closed body in subsonic flow"


def test_blunt_nose_pressure_stays_physical():
    f = PanelSystem(spheroid(1.0, 1.0), 0.5, 800).solve(0.0)
    stagnation = ((1 + 0.2 * 0.5**2) ** 3.5 - 1) / (0.7 * 0.5**2)
    assert f.cp.max() == pytest.approx(stagnation)
    assert f.info["supersonic_share"] == 0.0
    assert PanelSystem(spheroid(1.0, 1.0), 0.8, 800).solve(0.0).info["warnings"], "a sphere at Mach 0.8 is far beyond critical"


# --- shapes from CAD ---------------------------------------------------------------


def with_mesh(g: VehicleGeometry, squash: float = 1.0) -> VehicleGeometry:
    x, r = ogive(0.2, 0.027, 40)
    g.mesh = revolved_mesh(np.r_[0.0, 0.8 + x], np.r_[0.027, r], squash=squash)
    return g


def test_elliptical_fuselage_from_a_mesh():
    """Cross-flow along one axis of an ellipse sees 2 b / a on the area, b the other half axis."""
    ratio, alpha = 1.5, np.radians(1.0)
    s = PanelSystem(with_mesh(rocket(0.027, 0.2, 0.8), ratio), 0.0, 1200)
    along, across, diagonal = (s.solve(alpha, phi) for phi in (0.0, np.pi / 2, np.pi / 4))
    assert along.cn / alpha == pytest.approx(2 / ratio, rel=0.03)
    assert across.cn / alpha == pytest.approx(2 * ratio, rel=0.03)
    assert diagonal.cy / alpha == pytest.approx(ratio - 1 / ratio, rel=0.05), "the force leans toward the short axis"


def test_faceted_round_mesh_gives_the_exact_contour():
    plain, meshed = (PanelSystem(g, 0.0, 600) for g in (rocket(0.027, 0.2, 0.8), with_mesh(rocket(0.027, 0.2, 0.8))))
    np.testing.assert_array_equal(plain.grid.points, meshed.grid.points)
