"""What SU2 is told, and the axes it is told it in."""

import math
import os

import numpy as np
import pytest
from su2_shapes import cone_cylinder

from ember_sim.aero.su2.case import FreeStream, Su2Case, Su2Options, flow_axes, to_body, to_flow
from ember_sim.aero.su2.config import Reference, Wall, caveats, su2_config
from ember_sim.aero.su2.install import Su2NotFound, find_su2
from ember_sim.aero.su2.problem import WholeProblem

G = cone_cylinder(10.0)
WALLS = [Wall("wall0", ("wall0",), 2e-5), Wall("base", ("base",)), Wall("sting", ("sting",), counted=False)]
REF = Reference(G.ref_area, G.ref_diameter, G.length)


def entries(case, options=Su2Options(), markers=("axis", "far"), **kw) -> dict[str, str]:
    text = su2_config(case, WALLS, [w.marker for w in WALLS] + list(markers), REF, options, iterations=100, **kw)
    return dict(line.split("= ", 1) for line in text.splitlines())


def test_free_stream_reproduces_the_flight_reynolds_number():
    case = Su2Case(0.8, altitude=3000.0)
    e = entries(case)
    # 1976 standard atmosphere at 3 km: 0.90925 kg/m^3, 328.58 m/s, 1.6938e-5 Pa s
    expected = 0.90925 * 0.8 * 328.58 * G.ref_diameter / 1.6938e-5
    assert float(e["REYNOLDS_NUMBER"]) == pytest.approx(expected, rel=2e-3)
    assert float(e["REYNOLDS_LENGTH"]) == G.ref_diameter and e["AXISYMMETRIC"] == "YES" and e["SOLVER"] == "RANS"


def test_slow_flight_uses_the_incompressible_solver():
    case = Su2Case(0.1, math.radians(10.0), solver="3d", turbulence="sa")
    e = entries(case, markers=("symmetry", "far"))
    v = np.array([float(x) for x in e["INC_VELOCITY_INIT"].strip("( )").split(",")])
    np.testing.assert_allclose(v / np.linalg.norm(v), [math.cos(math.radians(10)), 0.0, math.sin(math.radians(10))], atol=1e-9)
    assert np.linalg.norm(v) == pytest.approx(34.03, rel=1e-3)
    assert e["SOLVER"] == "INC_RANS" and "MACH_NUMBER" not in e and "AXISYMMETRIC" not in e
    air = FreeStream.of(case)
    assert float(e["INC_DENSITY_INIT"]) * np.linalg.norm(v) * 0.1 / float(e["MU_CONSTANT"]) == pytest.approx(air.reynolds(0.1), rel=1e-6)


def test_boundary_conditions_and_what_counts_as_the_vehicle():
    e = entries(Su2Case(0.5))
    assert e["MARKER_SYM"] == "( axis )" and e["MARKER_FAR"] == "( far )"
    assert e["MARKER_MONITORING"] == "( wall0, base )", "a sting is no part of the vehicle"
    assert e["MARKER_HEATFLUX"] == "( wall0, 0, base, 0, sting, 0 )"
    assert e["WALL_ROUGHNESS"] == "( wall0, 2e-05 )"
    assert "WALL_ROUGHNESS" not in entries(Su2Case(0.5), Su2Options(rough=False))
    inviscid = entries(Su2Case(0.5, turbulence="euler"))
    assert inviscid["MARKER_EULER"] == "( wall0, base, sting )" and "MARKER_HEATFLUX" not in inviscid


def test_time_steps_go_on_where_a_run_was_stopped():
    case = Su2Case(0.5)
    first, largest = (float(v) for v in entries(case)["CFL_ADAPT_PARAM"].strip("( )").split(",")[2:4])
    assert float(entries(case)["CFL_NUMBER"]) == first and entries(case)["RESTART_SOL"] == "NO"
    again = entries(case, start="start.dat")
    assert again["RESTART_SOL"] == "YES" and again["SOLUTION_FILENAME"] == "start.dat" and first < float(again["CFL_NUMBER"]) < 100.0
    assert float(entries(case, start="start.dat", cfl=300.0)["CFL_NUMBER"]) == 300.0
    assert float(entries(case, start="start.dat", cfl=1e6)["CFL_NUMBER"]) == largest
    assert float(entries(case, cfl=300.0)["CFL_NUMBER"]) == first, "the undisturbed stream needs small steps"


def test_scheme_suits_the_mesh():
    """Thin prisms need a central scheme; everything else is upwind, with limited gradients where there may be shocks."""
    prisms = entries(Su2Case(0.3, solver="3d"), markers=("symmetry", "far"))
    assert prisms["CONV_NUM_METHOD_FLOW"] == "JST" and prisms["MUSCL_FLOW"] == "NO" and "CENTRAL_INC_JACOBIAN_FIX_FACTOR" not in prisms
    assert float(entries(Su2Case(0.1, solver="3d"), markers=("symmetry", "far"))["CENTRAL_INC_JACOBIAN_FIX_FACTOR"]) == 4.0
    slow, fast = entries(Su2Case(0.5)), entries(Su2Case(1.5))
    assert slow["CONV_NUM_METHOD_FLOW"] == fast["CONV_NUM_METHOD_FLOW"] == "ROE" and entries(Su2Case(0.1))["CONV_NUM_METHOD_FLOW"] == "FDS"
    assert slow["SLOPE_LIMITER_FLOW"] == "NONE" != fast["SLOPE_LIMITER_FLOW"]
    assert float(entries(Su2Case(0.5, solver="3d", turbulence="euler"), markers=("symmetry", "far"))["MUSCL_KAPPA_FLOW"]) == 0.5


def test_known_defects_of_su2_are_reported():
    assert "WALL_ROUGHNESS" not in entries(Su2Case(0.5, turbulence="sa")), "it crashes SU2 8.5"
    messages = caveats(Su2Case(0.5, turbulence="sa"), WALLS, Su2Options())
    assert len(messages) == 2 and "smooth" in messages[0] and "convection" in messages[1]
    slow = Su2Case(0.1, turbulence="sa")
    assert entries(slow)["CONV_NUM_METHOD_TURB"] == "BOUNDED_SCALAR" and len(caveats(slow, WALLS, Su2Options(rough=False))) == 0
    assert caveats(Su2Case(0.5), WALLS, Su2Options()) == [] == caveats(Su2Case(0.5, solver="3d", turbulence="euler"), WALLS, Su2Options())
    assert "drag" in caveats(Su2Case(0.5, solver="3d"), WALLS, Su2Options())[0]


def test_impossible_cases_are_refused():
    with pytest.raises(ValueError, match="3d"):
        Su2Case(0.5, alpha=0.1)
    with pytest.raises(ValueError, match="phi"):
        Su2Case(0.5, alpha=-0.1, solver="3d")
    with pytest.raises(ValueError, match="Mach"):
        Su2Case(0.0)


@pytest.mark.parametrize("phi", [0.0, 0.7, -2.0])
def test_flow_axes_follow_the_database_convention(phi):
    """The air must arrive along (cos a, 0, sin a), and force components must read (ca, cy, cn)."""
    alpha, ca, cn, cy = 0.2, 0.4, 1.3, -0.25
    axes = flow_axes(phi)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-14)
    assert np.linalg.det(axes) == pytest.approx(1.0)
    vehicle_velocity = np.array([math.sin(alpha) * math.cos(phi), math.sin(alpha) * math.sin(phi), math.cos(alpha)])
    np.testing.assert_allclose(-vehicle_velocity @ axes, [math.cos(alpha), 0.0, math.sin(alpha)], atol=1e-14)
    # F_b / (q S) as written in aero/database.py
    force_b = -np.array([cn * math.cos(phi) - cy * math.sin(phi), cn * math.sin(phi) + cy * math.cos(phi), ca])
    np.testing.assert_allclose(force_b @ axes, [ca, cy, cn], atol=1e-14)
    # A normal force at height z_cp gives a positive moment about SU2's y axis, and cl is the moment about -x.
    lever = np.array([0.0, 0.0, 0.8])
    moment = np.cross(lever @ axes, np.array([ca, cy, cn]))
    assert moment[1] == pytest.approx(0.8 * cn)
    spin_b = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(spin_b @ axes, [-1.0, 0.0, 0.0], atol=1e-14)
    # A side force at that height has the moment cs = 0.8 cy.
    found = dict(zip(("CMx", "CMy", "CMz"), moment))
    for name, expected in (("cm", 0.8 * cn), ("cs", 0.8 * cy), ("cl", 0.0)):
        column = WholeProblem.columns[name]
        assert (-1.0 if column.startswith("-") else 1.0) * found[column.lstrip("-")] == pytest.approx(expected, abs=1e-14), name


def test_points_convert_both_ways():
    p = np.array([[0.1, -0.2, 0.3], [0.0, 0.0, 1.2]])
    np.testing.assert_allclose(to_body(to_flow(p, 1.2, 0.4), 1.2, 0.4), p, atol=1e-14)
    np.testing.assert_allclose(to_flow(p, 1.2, 0.4)[1], [0.0, 0.0, 0.0], atol=1e-14, err_msg="the nose tip is the origin")


def test_missing_su2_is_explained(monkeypatch, tmp_path):
    monkeypatch.setenv("EMBER_SU2", str(tmp_path))
    with pytest.raises(Su2NotFound, match="EMBER_SU2"):
        find_su2()
    program = tmp_path / "bin" / ("SU2_CFD.exe" if os.name == "nt" else "SU2_CFD")
    program.parent.mkdir()
    program.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    for place in (tmp_path, program.parent, program):
        monkeypatch.setenv("EMBER_SU2", str(place))
        assert find_su2().solver == program
    with pytest.raises(Su2NotFound, match="mpiexec"):
        type(find_su2())(program, None).command("case.cfg", ranks=2)
