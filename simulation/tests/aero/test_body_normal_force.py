"""Normal force and damping of bodies of revolution: exact solutions, tunnel tests, limits."""

import numpy as np
import pytest
from test_model_shapes import ARCAS_REYNOLDS, air, arcas_robin, loads, nose_radius, rocket

from ember_sim.aero import axisymmetric, flow, shock_expansion
from ember_sim.aero.build import build_aero
from ember_sim.aero.coefficients import drag_breakdown, stability_breakdown, static_coefficients
from ember_sim.geometry.model import BodySegment, VehicleGeometry
from ember_sim.spec.vehicle import AeroOptions

DISC = np.pi / 4.0  # base area of a body of unit diameter


def plain_tube(diameter: float, length: float) -> VehicleGeometry:
    radius = 0.5 * diameter
    segment = BodySegment("tube", "tube", np.array([0.0, length]), np.array([radius, radius]), 0.0)
    return VehicleGeometry([segment], [], [], diameter, length, radius)


def test_gas_dynamics_tables():
    """NACA Report 1135: stagnation pressure behind a normal shock and Prandtl-Meyer flow at
    Mach 2, and the Mach number after turning that flow by 10 deg."""
    assert flow.stagnation_cp(2.0) == pytest.approx((5.640 - 1.0) / 2.8, abs=2e-3)
    assert np.degrees(flow.prandtl_meyer(2.0)) == pytest.approx(26.38, abs=0.01)
    assert flow.area_ratio(2.0) == pytest.approx(1.6875, abs=1e-3)
    assert flow.mach_after_turn(2.0, np.radians(10.0)) == pytest.approx(2.385, abs=2e-3)


def test_standard_atmosphere():
    """US Standard Atmosphere 1976 at 0, 5 and 15 km."""
    a = flow.standard_air(np.array([0.0, 5000.0, 15000.0]))
    np.testing.assert_allclose(a["density"], [1.2250, 0.73643, 0.19476], rtol=1e-4)
    np.testing.assert_allclose(a["sound_speed"], [340.29, 320.55, 295.07], rtol=1e-4)
    np.testing.assert_allclose(a["viscosity"], [1.7894e-5, 1.6282e-5, 1.4216e-5], rtol=1e-3)


@pytest.mark.parametrize("fineness, slopes", [
    (3, {3.0: 1.83, 4.24: 1.85, 5.05: 1.86, 6.28: 1.88}),
    (5, {3.0: 1.88, 4.24: 1.87, 6.28: 1.88}),
    (7, {3.0: 1.91, 4.24: 1.89, 5.05: 1.88, 6.28: 1.88}),
])
def test_exact_cones(fineness, slopes):
    """Normal-force slope of cones by first-order perturbation of the Taylor-Maccoll flow, against
    the exact values tabulated in NACA TN 3527 (second-hand)."""
    for mach, exact in slopes.items():
        assert flow.cone_flow(mach, np.arctan(0.5 / fineness))[2] == pytest.approx(exact, abs=6e-3)


@pytest.mark.parametrize("nose, fineness, tube, mach, slope, centre", [
    ("conical", 7, 6, 3.0, 2.80, 5.99), ("conical", 5, 10, 4.24, 3.27, 5.24), ("conical", 3, 10, 5.05, 3.55, 3.92),
    ("ogive", 7, 6, 4.24, 3.04, 4.87), ("ogive", 5, 10, 3.0, 3.20, 3.88), ("ogive", 5, 10, 6.28, 3.28, 4.34), ("ogive", 3, 4, 3.0, 3.13, 2.43),
])
def test_second_order_shock_expansion(nose, fineness, tube, mach, slope, centre):
    """The same method worked by hand in NACA TN 3527, Tables I and II (second-hand), with
    tangents to the ogive where this code takes chords. Over all 144 bodies of the report the
    slopes differ by 0.05 and the centres by 0.10 diameters rms. The largest differences here, 3.20
    against 3.07 and 3.88 against 3.70, belong to a body measured at 3.06 and 3.75."""
    s = np.linspace(0.0, 1.0, 21) if nose == "ogive" else np.array([0.0, 1.0])
    x = np.append(s * fineness, fineness + tube)
    r = np.append(0.5 * nose_radius(nose, s, fineness), 0.5)
    solved = shock_expansion.solve(mach, x, r)
    assert solved.slope_area / DISC == pytest.approx(slope, abs=0.14)
    assert solved.moment / solved.slope_area == pytest.approx(centre, abs=0.19)


def spheroid_factors(fineness: float) -> tuple[float, float]:
    """Lamb's inertia coefficients of a prolate spheroid, across and along its axis."""
    e = np.sqrt(1.0 - fineness**-2)
    log = np.log((1.0 + e) / (1.0 - e))
    along = 2.0 * (1.0 - e * e) / e**3 * (0.5 * log - e)
    across = 1.0 / e**2 - (1.0 - e * e) / (2.0 * e**3) * log
    return across / (2.0 - across), along / (2.0 - along)


@pytest.mark.parametrize("fineness", [1.5, 3.0, 8.0])
def test_potential_flow_about_spheroids(fineness):
    """A closed body feels no force but Munk's moment, 2 Vol (k_across - k_along) per radian."""
    t = np.linspace(0.0, np.pi, 121)
    x, r = 0.5 * fineness * (1.0 - np.cos(t)), 0.5 * np.sin(t)
    r[[0, -1]] = 0.0
    force, moment = axisymmetric.normal_force(x, r)
    across, along = spheroid_factors(fineness)
    volume = np.pi / 6.0 * fineness
    assert abs(force) < 1e-3 * moment
    assert moment == pytest.approx(2.0 * volume * (across - along), rel=2e-3)


def test_slender_limit_of_potential_flow():
    """A very slender nose carries 2 per radian on its base at the centroid of dS / dz."""
    s = np.linspace(0.0, 1.0, 41)
    x, r = axisymmetric.panels(np.append(40.0 * s, 80.0), np.append(0.5 * nose_radius("ogive", s, 40.0), 0.5), 1.0)
    force, moment = axisymmetric.normal_force(x, r)
    assert force / DISC == pytest.approx(2.0, rel=0.01)
    assert (80.0 - moment / force) / 40.0 == pytest.approx(7.0 / 15.0, abs=0.01)


@pytest.mark.parametrize("fineness, tube, reynolds, measured", [
    (3.0, 9.0, 6.7e5, {0.6: (2.46, 2.88), 0.9: (2.59, 3.05)}),
    (2.5, 7.0, 4.0e5, {0.8: (2.57, 2.78), 0.92: (2.65, 2.89)}),
    (3.0, 7.4, 1.0e6, {0.7: (2.31, 2.42), 0.9: (2.48, 2.70)}),
])
def test_ogive_cylinders_in_the_tunnel(fineness, tube, reynolds, measured):
    """Slope and centre of pressure (diameters from the tip) fitted over -2 to 4 deg, from three
    tunnels (second-hand). Slender-body theory, as in Barrowman's equations, gives 2 and 1.2 to
    1.4 diameters. This model is within 10 percent, and at most 0.7 diameters too far forward."""
    model = build_aero(rocket(fineness, 1.0, tube))
    alpha = np.radians(np.linspace(-2.0, 4.2, 7))
    for mach, (slope, centre) in measured.items():
        c = static_coefficients(model, mach, np.abs(alpha), reynolds=reynolds)
        cn, about_tip = np.sign(alpha) * c["cn"], np.sign(alpha) * (c["cn"] * (fineness + tube) - c["cm"])
        fit = np.polyfit(alpha, cn, 1)[0]
        assert fit == pytest.approx(slope, rel=0.10)
        assert -0.7 < np.polyfit(alpha, about_tip, 1)[0] / fit - centre < 0.2


def test_body_at_large_incidence():
    """Arcas Robin without fins at 6 to 22 deg, 36 readings of C_N from NASA TN D-4014 (second-hand;
    the tunnel holds +-0.03). The turbulent cross-flow level was not fitted to these."""
    readings = {
        1.5: [(6.12, 0.318), (8.34, 0.548), (12.51, 1.124), (14.73, 1.523), (16.9, 2.048), (21.53, 4.034)],
        1.8: [(6.23, 0.377), (8.43, 0.621), (12.63, 1.329), (14.93, 1.916), (17.13, 2.668), (21.71, 5.094)],
        2.3: [(6.14, 0.426), (8.16, 0.677), (12.56, 1.63), (14.71, 2.259), (16.96, 3.099), (21.22, 5.098)],
        2.96: [(5.81, 0.479), (7.84, 0.801), (12.2, 1.87), (14.3, 2.515), (16.48, 3.182), (20.53, 4.627)],
        3.96: [(6.25, 0.596), (8.26, 0.997), (12.61, 2.017), (14.61, 2.523), (16.73, 3.117), (20.69, 4.316)],
        4.63: [(5.98, 0.728), (7.96, 1.107), (12.22, 2.024), (14.21, 2.489), (16.32, 3.058), (20.21, 4.24)],
    }
    mach, alpha, cn = np.array([(m, a, c) for m, rows in readings.items() for a, c in rows]).T
    ours = static_coefficients(build_aero(arcas_robin(fins=False)), mach, np.radians(alpha), reynolds=ARCAS_REYNOLDS)["cn"]
    error = ours / cn - 1.0
    assert np.sqrt(np.mean(error**2)) < 0.11
    assert np.abs(error).max() < 0.25 and abs(error.mean()) < 0.05


#: Bodies alone below Mach 1: nose (diameters, shape, parameter), fineness, Mach number, diameter Reynolds number, and by
#: incidence in degrees the coefficient K in C_N = 2 sin(a) + K (planform / reference area) sin(a)^2.
AT_INCIDENCE = {
    "AEDC-TR-75-125, laminar": ((2.0, "parabolic", 0.67), 10.0, 0.59, 1.0e5, {9.4: 0.19, 11.4: 0.50, 13.4: 0.67, 15.4: 0.75, 17.5: 0.85, 19.5: 0.84}),
    "AEDC-TR-75-125, laminar again": ((2.0, "parabolic", 0.67), 10.0, 0.59, 1.33e5, {9.4: 0.47, 11.4: 0.48, 13.4: 0.58, 15.4: 0.62, 17.5: 0.75, 19.5: 0.85}),
    "AEDC-TR-75-125, turbulent": ((2.0, "parabolic", 0.67), 10.0, 0.59, 1.4e6, {9.4: 0.51, 11.4: 0.50, 13.4: 0.53, 15.4: 0.54, 17.5: 0.545, 19.5: 0.555}),
    "TM X-3128, laminar": ((5.0, "ogive", 0.0), 12.0, 0.6, 2.2e5, {10.0: 0.74, 12.1: 0.50, 14.1: 0.56, 16.1: 0.88, 20.1: 1.03, 24.0: 1.00, 26.2: 1.04}),
    "TM X-3128, turbulent": ((5.0, "ogive", 0.0), 12.0, 0.6, 6.5e5, {12.1: 0.52, 14.1: 0.52, 16.1: 0.50, 20.1: 0.57, 24.0: 0.58, 26.2: 0.58}),
    "TN D-1297, turbulent": ((3.0, "ogive", 0.0), 10.7, 0.3, 3.0e6, {10.0: 0.57, 12.0: 0.56, 15.0: 0.53, 17.5: 0.53, 20.0: 0.52, 24.0: 0.58}),
}


@pytest.mark.parametrize("name, tolerance", [("AEDC-TR-75-125, laminar", 0.08), ("AEDC-TR-75-125, laminar again", 0.06), ("AEDC-TR-75-125, turbulent", 0.06),
                                             ("TM X-3128, laminar", 0.14), ("TM X-3128, turbulent", 0.06), ("TN D-1297, turbulent", 0.06)])
def test_bodies_at_10_to_26_degrees_below_mach_one(name, tolerance):
    """Normal force within ``tolerance`` root mean square; all readings second-hand. A laminar wake has to build up along
    the body: with the drag of a long cylinder from the nose on, the three laminar runs were off by 18 to 27 percent.
    Only the first two were used to choose the onset. Between Reynolds numbers of 1.6 and 4.5e5, where separation
    turns turbulent, tunnels disagree by a factor of two in K and the model reads up to 40 percent high."""
    (nose, shape, parameter), fineness, mach, reynolds, readings = AT_INCIDENCE[name]
    g = rocket(nose, 1.0, fineness - nose, shape=shape, parameter=parameter)
    alpha, k = np.radians(list(readings)), np.array(list(readings.values()))
    planform = sum(np.trapezoid(2.0 * s.r, s.z) for s in g.segments) / DISC
    measured = 2.0 * np.sin(alpha) + k * planform * np.sin(alpha) ** 2
    error = static_coefficients(build_aero(g), mach, alpha, reynolds=reynolds)["cn"] / measured - 1.0
    assert np.sqrt(np.mean(error**2)) < tolerance


def test_a_laminar_wake_builds_up_from_the_upstream_end():
    """At small incidence it adds next to nothing, at large incidence most of the body is behind its onset. In tail-first
    flight the nose is the downstream end."""
    model = build_aero(plain_tube(0.1, 1.0))
    attached = stability_breakdown(model, 0.1)["body"]["cn_alpha"][0]
    alpha = np.radians([4.0, 25.0])
    c = static_coefficients(model, 0.1, alpha, reynolds=1e5)
    extra = c["cn"] - attached * np.sin(alpha) * np.cos(0.5 * alpha)
    assert extra[0] < 0.03 * c["cn"][0] and extra[1] > 0.4 * c["cn"][1]
    back = static_coefficients(model, 0.1, np.pi - alpha, reynolds=1e5)
    assert float(c["z_cp"][1]) < 0.6 and float(back["z_cp"][1]) > 0.4


@pytest.mark.parametrize("fineness, measured", [(5, 0.74), (10, 0.82), (20, 0.91), (40, 0.98)])
def test_cylinder_across_the_wind(fineness, measured):
    """Finite circular cylinders below the critical Reynolds number (table in White, *Fluid
    Mechanics*; the value at 20 confirmed through Autodesk's verification manual, the others from
    memory). Above it the wake narrows and drag falls by about 40 percent."""
    model = build_aero(plain_tube(0.05, 0.05 * fineness))
    slow, fast = (float(static_coefficients(model, 0.05, np.pi / 2, reynolds=re)["cn"]) * DISC / fineness for re in (5e4, 5e5))
    assert slow == pytest.approx(measured, rel=0.03)
    assert fast / slow == pytest.approx(0.62, abs=0.01)


def test_strips_do_not_change_the_answer():
    """They only resolve how the separated load is spread, in steady flight and in a turn."""
    g = rocket(0.25, 0.18, 0.91, shape="conical")
    few, many = (build_aero(g, AeroOptions(strips=n)) for n in (12, 200))
    for v, w in (((20.0, 0.0, 40.0), (0.0, 0.0, 0.0)), ((8.0, 3.0, 5.0), (0.5, 4.0, 0.0)), ((0.0, 0.0, 0.0), (0.0, 6.0, 0.0))):
        a, b = (loads(m, v, w, (0.0, 0.0, 0.6)) for m in (few, many))
        scale = float(b.moment_b.norm())
        np.testing.assert_allclose(a.force_b, b.force_b, atol=0.01 * float(b.force_b.norm()))
        np.testing.assert_allclose(a.moment_b, b.moment_b, atol=0.02 * scale)


@pytest.mark.parametrize("cg", [0.3, 0.58, 0.8])
def test_pitch_damping_of_a_body(cg):
    """Slender-body theory for a pointed body turning about a CG that flies straight: the lateral
    momentum shed at the base leaves -rho U S_b z_cg^2 per rad/s, Cmq + Cma' = -4 (z_cg / d)^2,
    wherever the nose carries its lift. Boundary-layer displacement adds 5 percent here."""
    g = rocket(0.25, 0.18, 0.91, shape="conical")
    model, speed, rate = build_aero(g), 50.0, 1e-3
    moment = [float(loads(model, (0.0, 0.0, speed), (0.0, s * rate, 0.0), (0.0, 0.0, cg)).moment_b[0, 1]) for s in (1, -1)]
    damping = (moment[0] - moment[1]) / (2.0 * rate)
    assert damping == pytest.approx(-1.2 * speed * g.ref_area * cg**2, rel=0.06)


def test_skin_friction_damps_the_spin_of_a_bare_body():
    """Wall shear follows the helix of the flow over a spinning tube: tau r A = (cf rho V / 2) w r^2 A."""
    d, speed, spin = 0.076, 60.0, 4.0
    model = build_aero(plain_tube(d, 0.95))
    friction = drag_breakdown(model, speed / 340.0)["tube"]["friction"][0] * model.ref_area
    same_air = air(viscosity=1.7894e-5 * 1.2 / 1.225 * 340.0 / 340.294)             # Reynolds number of the breakdown
    for direction in (1.0, -1.0):
        roll = loads(model, (0.0, 0.0, direction * speed), (0.0, 0.0, spin), state=same_air).moment_b[0]
        assert float(roll[2]) == pytest.approx(-0.5 * 1.2 * speed * friction * (0.5 * d) ** 2 * spin, rel=2e-3)
        np.testing.assert_allclose(roll[:2], 0.0, atol=1e-12)


def test_tail_first_flight():
    """The base is now the front: its lift acts there, and the lateral momentum leaves at the
    nose. So the damping arm runs from the CG to the nose."""
    g = rocket(0.25, 0.18, 0.91, shape="conical")
    model, speed, rate = build_aero(g), 50.0, 1e-3
    damping = [(float(loads(model, (0, 0, -speed), (0, rate, 0), (0, 0, z)).moment_b[0, 1])
                - float(loads(model, (0, 0, -speed), (0, -rate, 0), (0, 0, z)).moment_b[0, 1])) / (2 * rate) for z in (0.3, 0.6)]
    assert max(damping) < 0.0
    assert damping[0] / damping[1] == pytest.approx(((1.16 - 0.3) / (1.16 - 0.6)) ** 2, rel=0.01)
    c = static_coefficients(model, 0.15, np.pi - 0.02)
    assert c["ca"] < -0.8 and 0.0 < c["cn"] < 0.05


def test_boattail_takes_lift_away():
    """Three quarters of what potential flow says, fitted to the two Arcas models without fins:
    slope of the pitching moment about 70 percent of the length, per radian, at Mach 0.6 and 0.8
    (NASA TN D-4013, second-hand)."""
    alpha = np.radians([-3.04, -2.06, -0.03, 2.0, 4.03])
    for long, measured in ((False, (25.9, 25.9)), (True, (35.6, 36.7))):
        g = arcas_robin(long=long, fins=False)
        model = build_aero(g)
        for mach, moment in zip((0.6, 0.8), measured):
            c = static_coefficients(model, mach, np.abs(alpha), reynolds=ARCAS_REYNOLDS)
            cm = np.sign(alpha) * (c["cm"] - c["cn"] * 0.3 * g.length / g.ref_diameter)
            assert np.polyfit(alpha, cm, 1)[0] == pytest.approx(moment, rel=0.025)


def test_a_segment_of_three_points_keeps_its_shape():
    """A nose on a tube drawn as one segment flies like the same drawn as two."""
    z, r = np.array([0.0, 0.8, 1.0]), np.array([0.05, 0.05, 0.0])
    whole = VehicleGeometry([BodySegment("body", "nose", z, r, 0.0)], [], [], 0.1, 1.0, 0.05)
    pieces = VehicleGeometry([BodySegment("tube", "tube", z[:2], r[:2], 0.0), BodySegment("nose", "nose", z[1:], r[1:], 0.0)], [], [], 0.1, 1.0, 0.05)
    a, b = (static_coefficients(build_aero(g), np.array([0.3, 2.0]), 0.05) for g in (whole, pieces))
    for name in ("ca", "cn", "cm"):
        np.testing.assert_allclose(a[name], b[name], rtol=1e-6)


def test_flared_cone():
    """A blunt cone with an 18.5 deg flare, slope and centre of pressure (base diameters from the tip)
    fitted over 0 to 12 deg, NASA TN D-4865 (second-hand). From Mach 2.96 the laminar boundary layer
    of the test left the flare, which no attached-flow method models."""
    joint, blend = 0.0977517, 0.34302                       # base diameters; two arcs make the nose
    x = [np.linspace(0.0, joint, 40), np.linspace(joint, blend, 40)[1:], np.array([1.1006, 1.609])]
    r = [np.sqrt(np.maximum(0.257**2 - (0.257 - x[0]) ** 2, 0.0)), np.sqrt(0.429**2 - (x[1] - 0.3635786) ** 2) - 0.135, np.array([0.3299, 0.5])]
    x, r, cuts = np.concatenate(x), np.concatenate(r), [80, 79, 78, 0]
    segments = [BodySegment(n, "transition", 1.609 - x[a : b + 1][::-1], r[a : b + 1][::-1], 0.0) for n, a, b in zip(("flare", "cone", "nose"), cuts[1:], cuts)]
    model = build_aero(VehicleGeometry(segments, [], [], 1.0, 1.609, 0.5))
    alpha = np.radians([0.0, 4.0, 8.0, 12.0])
    for mach, slope, centre in ((1.5, 1.650, 0.81), (1.9, 1.800, 0.89), (2.3, 1.667, 0.92)):
        c = static_coefficients(model, mach, alpha, reynolds=3e5)
        fit = np.polyfit(alpha, c["cn"], 1)[0]
        assert fit == pytest.approx(slope, rel=0.2)
        assert np.polyfit(alpha, c["cn"] * 1.609 - c["cm"], 1)[0] / fit == pytest.approx(centre, abs=0.12)


def test_radius_steps_and_flat_fronts():
    """A step of area lifts like the shoulder it replaces; a tube without a nose still lifts 2."""
    def body(shoulder):
        tail = BodySegment("tail", "tube", np.array([0.0, 0.5]), np.array([0.03, 0.03]), 0.0)
        cone = [BodySegment("shoulder", "transition", np.array([0.5, 0.5 + shoulder]), np.array([0.03, 0.02]), 0.0)] if shoulder else []
        front = BodySegment("front", "tube", np.array([0.5 + shoulder, 0.9]), np.array([0.02, 0.02]), 0.0)
        nose = BodySegment("nose", "nose", np.array([0.9, 1.0]), np.array([0.02, 0.0]), 0.0)
        return VehicleGeometry([tail, *cone, front, nose], [], [], 0.06, 1.0, 0.03)

    step, short = (stability_breakdown(build_aero(body(s)), 0.2)["body"] for s in (0.0, 0.01))
    assert step["cn_alpha"][0] == pytest.approx(short["cn_alpha"][0], rel=0.02)
    assert step["z_cp"][0] == pytest.approx(short["z_cp"][0], abs=0.01)
    assert stability_breakdown(build_aero(plain_tube(0.05, 0.5)), 0.2)["body"]["cn_alpha"][0] == pytest.approx(2.0, rel=0.12)
