"""Mass, CG and inertia of solids and shells against closed forms and OpenRocket."""

import numpy as np
import pytest

from ember_sim.geometry.massprops import cylinder, inner_profile, revolved, shell, tube_mass, with_mass
from ember_sim.geometry.shapes import nose_profile, transition_profile

RHO, L, R = 1000.0, 0.3, 0.05


def standing(profile, length):
    """Profile as ascending stations with the base at z = 0."""
    x, r = profile
    return (length - x)[::-1], r[::-1]


def check(item, mass, cg, transverse, axial, rel):
    assert item.mass == pytest.approx(mass, rel=rel)
    assert item.cg[2] == pytest.approx(cg, rel=rel)
    np.testing.assert_allclose(np.diag(item.inertia), [transverse, transverse, axial], rtol=rel)
    assert np.count_nonzero(item.inertia - np.diag(np.diag(item.inertia))) == 0


def test_cone():
    m = RHO * np.pi * R**2 * L / 3
    check(revolved("", RHO, *standing(nose_profile("conical", None, L, R), L)), m, L / 4, m * (3 * R**2 / 20 + 3 * L**2 / 80), 0.3 * m * R**2, 1e-12)


def test_cylinder():
    m = RHO * np.pi * R**2 * L
    exact = (m, L / 2, m * (R**2 / 4 + L**2 / 12), m * R**2 / 2)
    check(revolved("", RHO, [0.0, 0.1, L], [R, R, R]), *exact, 1e-12)
    check(cylinder("", tube_mass(RHO, L, 2 * R), 0.0, L, 2 * R), *exact, 1e-12)


@pytest.mark.parametrize("length", [L, R], ids=["half ellipsoid", "hemisphere"])
def test_half_ellipsoid(length):
    m = RHO * 2 / 3 * np.pi * R**2 * length
    transverse = m * (R**2 + length**2) / 5 - m * (3 * length / 8) ** 2
    check(revolved("", RHO, *standing(nose_profile("elliptical", None, length, R), length)), m, 3 * length / 8, transverse, 0.4 * m * R**2, 3e-7)


def test_conical_shell_is_the_difference_of_two_cones():
    wall, half_angle = 0.002, np.arctan(R / L)
    ri = R - wall / np.cos(half_angle)
    li = ri / np.tan(half_angle)
    mo, mi = (RHO * np.pi * r**2 * h / 3 for r, h in ((R, L), (ri, li)))
    m, cg = mo - mi, (mo * L / 4 - mi * li / 4) / (mo - mi)
    about_base = lambda m, r, h: m * (3 * r**2 / 20 + h**2 / 10)  # noqa: E731
    transverse = about_base(mo, R, L) - about_base(mi, ri, li) - m * cg**2
    check(shell("", RHO, *standing(nose_profile("conical", None, L, R), L), wall), m, cg, transverse, 0.3 * (mo * R**2 - mi * ri**2), 1e-9)


def test_hemispherical_shell_is_the_difference_of_two_hemispheres():
    wall = 0.004
    ri = R - wall
    mo, mi = (RHO * 2 / 3 * np.pi * r**3 for r in (R, ri))
    m, cg = mo - mi, 3 / 8 * (mo * R - mi * ri) / (mo - mi)
    axial = 0.4 * (mo * R**2 - mi * ri**2)
    check(shell("", RHO, *standing(nose_profile("elliptical", None, R, R), R), wall), m, cg, axial - m * cg**2, axial, 3e-7)


def test_wall_is_measured_normal_to_a_curved_surface():
    """The inside of a tangent-ogive shell is a concentric arc."""
    wall, rho = 0.004, (R**2 + L**2) / (2 * R)
    z, r = inner_profile(*standing(nose_profile("ogive", 1.0, L, R), L), wall)
    exact = np.sqrt((rho - wall) ** 2 - z**2) - (rho - R)
    inside = exact > 1e-4
    np.testing.assert_allclose(r[inside], exact[inside], atol=1e-7)
    assert np.all(r[~inside] < 2e-4) and np.all(r >= 0)


def test_thin_shell_tends_to_area_times_thickness():
    e = np.sqrt(1 - (R / L) ** 2)
    area = np.pi * R**2 * (1 + L / (R * e) * np.arcsin(e))  # half of a prolate spheroid
    z, r = standing(nose_profile("elliptical", None, L, R), L)
    errors = [shell("", 1.0, z, r, wall).mass / (area * wall) - 1 for wall in (1e-4, 1e-5)]
    assert abs(errors[1]) < 2e-4 and errors[0] / errors[1] == pytest.approx(10, rel=0.02)


def test_walls_thicker_than_the_radius_leave_a_solid():
    z, r = standing(nose_profile("ogive", None, L, R), L)
    solid = revolved("", RHO, z, r).mass
    assert shell("", RHO, z, r, 1.2 * R).mass == pytest.approx(solid, rel=1e-12)
    assert shell("", RHO, z, r, None).mass == solid
    assert 0.9 * solid < shell("", RHO, z, r, 0.8 * R).mass < solid


def test_degenerate_cylinders_and_rescaling():
    np.testing.assert_array_equal(cylinder("", 2.0, 0.3, 0.0, 0.0).inertia, np.zeros((3, 3)))
    rod = cylinder("", 2.0, 0.1, 0.6, 0.0, xy=(0.01, 0.02))
    np.testing.assert_allclose(rod.cg, [0.01, 0.02, 0.4])
    np.testing.assert_allclose(np.diag(rod.inertia), [0.06, 0.06, 0.0])
    np.testing.assert_allclose(with_mass(rod, 1.0).inertia, 0.5 * rod.inertia)


# OpenRocket 26.11-SNAPSHOT (commit e91a3a2), run as a program: solid, or shell 2 mm thick, of
# 1000 kg/m^3. Noses 250 mm long and 80 mm wide, boat-tails 60 mm long from 127 to 87 mm.
# Mass (kg), CG from the fore end (m), transverse and axial inertia per mass (m^2).
OPENROCKET = """
nose ogive      1.0  0      0.6750705692983783  0.17144757175389164  0.003150587602534498  6.107100366265624e-4
nose ogive      0.5  0      0.49520144338814576 0.181446392064294    0.0028289659755318178 5.128456607694755e-4
nose elliptical 1.0  0      0.8376971186615936  0.15625870335010425  0.004029905539238741  6.400220092435111e-4
nose power      0.75 0      0.5026500014119267  0.178572344624209    0.003084354410979928  5.000009827126162e-4
nose parabolic  0.5  0      0.49334166740001817 0.18160395380168748  0.0028219621786545676 5.121657749649319e-4
nose haack      0.0  0      0.6283012124965018  0.17187577225494016  0.00329563278111605   5.694280751308547e-4
nose ogive      1.0  0.002  0.08183337431519527 0.15652813220545306  0.004176351499407462  0.0010427483153349316
nose elliptical 1.0  0.002  0.09641694607826524 0.1436722891088872   0.004951249321226925  0.0011320661102738974
nose haack      0.0  0.002  0.07936027002907861 0.15567803252096327  0.004336149445782325  9.604408298464981e-4
tail ogive      0.5  0      0.5709505758367481  0.026428455134583587 0.0010740870380118032 0.001579043590826454
tail elliptical 1.0  0      0.6255738407506412  0.026775364416808976 0.0011370714471806505 0.0017207363138548601
tail power      0.5  0      0.5583753313558472  0.026387994399782233 0.0010597279300445578 0.0015455491458547827
tail parabolic  0.5  0      0.5684924837414549  0.026407986514048912 0.0010714008853700916 0.0015729309859376824
tail haack      0.0  0      0.5881348494058208  0.026406125833113827 0.0010954764291125762 0.0016279689695041615
tail ogive      1.0  0.002  0.045011355760603354 0.029249310834936055 0.001899197256367925 0.0032073489313853274
tail haack      0.0  0.002  0.043393008991877514 0.02866772915449572  0.0018209725049512459 0.003055343696512604
"""


@pytest.mark.parametrize("row", OPENROCKET.strip().splitlines(), ids=lambda row: "-".join(row.split()[:4]))
def test_agrees_with_openrocket(row):
    kind, shape, param, wall, *theirs = row.split()
    mass, cg, transverse, axial = map(float, theirs)
    if kind == "nose":
        length, profile = 0.25, nose_profile(shape, float(param), 0.25, 0.04)
    else:
        length, profile = 0.06, transition_profile(shape, float(param), 0.06, 0.0635, 0.0435)
    item = shell("", RHO, *standing(profile, length), float(wall) or None)
    # OpenRocket thickens a sloping wall in the radial direction, which leaves out its curvature.
    rel = 2e-3 if float(wall) else 3e-4
    assert item.mass == pytest.approx(mass, rel=rel)
    assert length - item.cg[2] == pytest.approx(cg, rel=rel)
    np.testing.assert_allclose(np.diag(item.inertia)[[0, 2]] / item.mass, [transverse, axial], rtol=rel)
