"""Real SU2 runs against exact solutions and published relations. Skipped where SU2 is not installed."""

import numpy as np
import pytest
from su2_shapes import barrowman, cone_cylinder, fin_set, ogive_cylinder, spheroid

from ember_sim.aero.drag import skin_friction
from ember_sim.aero.flow import cone_flow
from ember_sim.aero.panel import panel_solve
from ember_sim.aero.su2 import Su2Case, Su2NotFound, Su2Options, find_su2, run_su2, su2_database
from ember_sim.aero.su2.case import FreeStream


def installed() -> bool:
    try:
        find_su2()
    except Su2NotFound:
        return False
    return True


pytestmark = [pytest.mark.slow, pytest.mark.skipif(not installed(), reason="SU2 is not installed")]


@pytest.mark.parametrize("half_angle, mach", [(10.0, 2.0), (20.0, 2.0), (10.0, 1.5)])
def test_cone_pressure_follows_taylor_and_maccoll(half_angle, mach, tmp_path):
    g = cone_cylinder(half_angle)
    s = run_su2(g, Su2Case(mach, turbulence="euler"), tmp_path)
    exact = float((cone_flow(mach, np.radians(half_angle))[0] - 1.0) / (0.7 * mach**2))
    assert s.info["converged"], s.info["warnings"]
    assert s.ca_parts["pressure"] == pytest.approx(exact, rel=0.015)
    assert np.isnan(s.ca), "without viscosity there is no total drag"
    nose = 0.05 / np.tan(np.radians(half_angle))
    x = g.length - s.mesh.vertices[s.mesh.faces].mean(1)[:, 2]
    np.testing.assert_allclose(s.cp[(x > 0.3 * nose) & (x < 0.8 * nose)], exact, rtol=0.02, err_msg="constant along the cone")


def test_closed_body_has_no_drag_at_low_speed(tmp_path):
    """D'Alembert's paradox, and the pressure on a 3:1 spheroid from potential theory."""
    s = run_su2(spheroid(0.3, 0.1), Su2Case(0.1, turbulence="euler"), tmp_path, options=Su2Options(refine=1.5))
    assert s.info["converged"] and abs(s.ca_parts["pressure"]) < 2e-3
    e = np.sqrt(1.0 - 1.0 / 9.0)
    axial = 2.0 * (1.0 - e**2) / e**3 * (np.arctanh(e) - e)             # Lamb, Hydrodynamics, art. 114
    p = s.mesh.vertices[s.mesh.faces].mean(1) - [0.0, 0.0, 0.15]
    r2 = p[:, 0] ** 2 + p[:, 1] ** 2
    normal_z = (p[:, 2] / 0.15**2) / np.sqrt(r2 / 0.05**4 + p[:, 2] ** 2 / 0.15**4)
    exact = 1.0 - (1.0 + axial / (2.0 - axial)) ** 2 * (1.0 - normal_z**2)
    middle = np.abs(p[:, 2]) < 0.12
    assert np.abs(s.cp - exact)[middle].max() < 0.03


def test_friction_and_base_drag_of_a_long_body(tmp_path):
    """Friction like that of a flat plate; base drag within the scatter of steady turbulence models."""
    g, case = ogive_cylinder(), Su2Case(0.5)
    s = run_su2(g, case, tmp_path)
    assert s.info["converged"], s.info["warnings"]
    assert 0.3 < s.info["y_plus_mean"] < 1.5
    wetted = sum(2.0 * np.pi * np.trapezoid(part.r, part.z) for part in g.segments) / g.ref_area
    plate = wetted * float(skin_friction(FreeStream.of(case).reynolds(g.length), 0.5))      # Prandtl-Schlichting
    assert s.ca_parts["friction"] == pytest.approx(plate, rel=0.06)
    assert abs(s.ca_parts["pressure"]) < 0.005 and 0.11 < s.ca_parts["base"] < 0.16
    assert s.ca == pytest.approx(sum(s.ca_parts.values()))
    speed = np.linalg.norm(s.slices[0].fields["velocity"], axis=-1)
    assert np.nanmin(speed) < 0.1 and np.isnan(speed).any(), "dead air behind the base, nothing inside the body"


def test_a_sweep_restarts_from_the_neighbouring_mach_number(tmp_path):
    """The second case starts from the first, converted to its own Mach number, and needs fewer iterations."""
    g, solutions = cone_cylinder(10.0), []
    cases = [Su2Case(m, turbulence="euler") for m in (0.4, 0.5)]
    db = su2_database(g, cases, tmp_path, on_solution=solutions.append)
    assert [p.mach for p in db.points] == [0.4, 0.5] and db.matches(g)
    first, second = solutions
    assert second.info["iterations"] < 0.8 * first.info["iterations"]
    # Suction behind the shoulder grows with Mach number, by roughly Prandtl and Glauert's 6 percent.
    x = g.length - first.mesh.vertices[first.mesh.faces].mean(1)[:, 2]
    tube = (x > 0.29) & (x < 0.36)
    assert second.cp[tube].mean() / first.cp[tube].mean() == pytest.approx(1.06, abs=0.05)


def test_finned_rocket_in_three_dimensions(tmp_path):
    """Normal force and centre of pressure of a coarse Euler solution against the panel method and Barrowman's."""
    g = ogive_cylinder(nose=0.15, tube=0.45, radius=0.025, fins=[fin_set(4, root=0.08, tip=0.05, span=0.05, sweep=0.03, thickness=0.003, radius=0.025, z_le=0.08)])
    alpha, d = np.radians(4.0), g.ref_diameter
    s = run_su2(g, Su2Case(0.4, alpha, solver="3d", turbulence="euler"), tmp_path, options=Su2Options(refine=0.5))
    assert s.info["converged"], s.info["warnings"]
    potential = panel_solve(g, 0.4, alpha)
    assert s.cn == pytest.approx(potential.cn, rel=0.1)
    assert s.cm / s.cn == pytest.approx(potential.cm / potential.cn, abs=0.25), "in diameters"
    slope, station = barrowman(g, 0.4)
    assert slope * alpha < s.cn < 1.3 * slope * alpha, "his method leaves out the lift that the fins induce on the body"
    assert s.cm / s.cn * d == pytest.approx(station, abs=0.6 * d)
    assert s.cy == 0.0 and np.isnan(s.ca) and set(s.mesh.groups) == {"nose", "tube", "fins"}

    # Air comes from the side the vehicle moves toward, so the pressure is higher there: +x for phi = 0.
    faces = s.mesh.vertices[s.mesh.faces]
    normal = 0.5 * np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    force = -s.cp[:, None] * normal / g.ref_area
    assert force[:, 0].sum() == pytest.approx(-s.cn, rel=0.03) and abs(force[:, 1].sum()) < 1e-3, "pressures and coefficients tell the same"
    # Attached flow leaves the tube between nose and fins unloaded; too much dissipation would separate it.
    start, stop = s.mesh.groups["tube"]
    z = faces[start:stop].mean(axis=1)[:, 2] / d
    assert abs(force[start:stop, 0][(z > 3.0) & (z < 7.0)].sum()) < 0.05
