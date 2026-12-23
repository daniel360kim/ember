"""Whole vehicles: wind tunnels, ballistic ranges, Barrowman's hand calculations, OpenRocket and
the panel method. Tolerances are what the model achieves, not what one would wish."""

import numpy as np
import pytest
from test_model_shapes import ARCAS_REYNOLDS, INCH, arcas_robin, basic_finner, fin_set, loads, rocket

from ember_sim.aero import build_aero, drag_breakdown, stability_breakdown, static_coefficients
from ember_sim.geometry.model import DragItem


@pytest.fixture(scope="module")
def finner():
    return build_aero(basic_finner())


# -- Barrowman ---------------------------------------------------------------------------------


@pytest.mark.parametrize("nose, tube, body, fin, printed", [
    # Aerobee 350 upper stage; J. S. and J. A. Barrowman, NARAM-8, 1966, pp. 47-50.
    (110.0, 340.45, 22.0, (4, 50.0, 25.0, 34.2, 34.2, 400.45), (19.5, 425.37, 391.0)),
    # Centuri Javelin; J. S. Barrowman, TIR-33, 1970, pp. 21-22.
    (3.6, 9.2, 0.75, (4, 1.6, 0.85, 1.65, 0.75, 11.2), (33.9, 11.86, 11.3)),
])
def test_barrowman_hand_calculations(nose, tube, body, fin, printed):
    """Inches and slopes per radian, printed values second-hand.

    His equations count the extra load on the fins, 1 + tau, but not the one the fins put on the
    body, which this model has: (1 + tau)^2 in all. Taking that out, the fins agree within 5
    percent. The total slope is higher by the share he leaves out, and the centre of pressure
    stays within 1 percent of the length."""
    count, root, tip, span, sweep, station = fin
    length, tau = nose + tube, 0.5 * body / (0.5 * body + span)
    fins = fin_set(count, root * INCH, tip * INCH, span * INCH, sweep * INCH, 0.5 * body * INCH, ahead=(length - station - root) * INCH)
    b = stability_breakdown(build_aero(rocket(nose * INCH, body * INCH, tube * INCH, [fins])), 0.05)
    slope, centre, total = printed
    assert b["fins"]["cn_alpha"][0] / (1.0 + tau) == pytest.approx(slope, rel=0.05)
    assert length - b["fins"]["z_cp"][0] / INCH == pytest.approx(centre, abs=0.06 * root)
    assert length - b["total"]["z_cp"][0] / INCH == pytest.approx(total, abs=0.01 * length)


def test_aerobee_in_the_tunnel():
    """Measured centre of pressure at Mach 0.6: 394 in from the tip (NARAM-8 p. 50)."""
    fins = fin_set(4, 50.0 * INCH, 25.0 * INCH, 34.2 * INCH, 34.2 * INCH, 11.0 * INCH)
    model = build_aero(rocket(110.0 * INCH, 22.0 * INCH, 340.45 * INCH, [fins]))
    assert 450.45 - float(static_coefficients(model, 0.6, 0.0)["z_cp"]) / INCH == pytest.approx(394.0, abs=2.5)


# -- Basic Finner ------------------------------------------------------------------------------


def test_basic_finner_normal_force(finner):
    """Slope and centre of pressure (diameters from the tip): tunnels at low speed, then the DREV
    free-flight range from Mach 1.08 (second-hand). Above Mach 1.5 the missing 8 to 15 percent of
    slope is the thickness of the real fins' 8 percent wedges, which linear theory ignores."""
    mach = np.array([0.05, 0.5, 0.78, 0.92, 1.077, 1.293, 1.832, 2.375, 2.718, 3.147])
    slope = np.array([13.9, 15.0, 16.1, 18.1, 18.47, 18.27, 11.78, 10.52, 9.01, 8.69])
    centre = np.array([8.09, 8.14, 8.31, 8.36, 8.35, 8.29, 7.87, 7.30, 7.19, 6.93])
    c = static_coefficients(finner, mach, 0.0)
    np.testing.assert_allclose(c["cn_alpha"], slope, rtol=0.16)
    np.testing.assert_allclose(10.0 - c["z_cp"] / 0.03, centre, atol=0.3)


def rate_derivative(model, mach, axis, cg):
    """Moment coefficient per ``rate d / 2 V`` about body ``axis``."""
    g, e = model.tables, 1e-2
    speed = 340.0 * mach
    w = np.zeros(3)
    w[axis] = e
    moment = [float(loads(model, (0.0, 0.0, speed), s * w, (0.0, 0.0, cg)).moment_b[0, axis]) for s in (1, -1)]
    d = g.ref_diameter
    return (moment[0] - moment[1]) / (2 * e) / (0.5 * 1.2 * speed**2 * g.ref_area * d) * 2 * speed / d


def test_basic_finner_roll_damping(finner):
    """Naval Ordnance Laboratory range tests, and one tunnel value at low speed (second-hand)."""
    measured = {1.53: -24.39, 2.03: -19.34, 2.27: -17.01, 2.54: -16.13, 2.76: -14.44}
    ours = [rate_derivative(finner, m, 2, 0.135) for m in measured]
    np.testing.assert_allclose(ours, list(measured.values()), rtol=0.08)
    assert rate_derivative(finner, 0.22, 2, 0.135) == pytest.approx(-18.0, rel=0.18)


def test_roll_damping_against_strip_theory(finner):
    """Strip theory loads every strip of a fin as an isolated wing at the helix angle p y / V. It
    misses that a rolling fin sheds a stronger wake and works in its neighbours' downwash, so it
    is an upper bound. It becomes right at high Mach number, where the fins hardly feel each other
    and only their tips lose lift."""
    f, d = finner.tables.fin_sets[0][1], 0.03
    ratio = {}
    for mach in (0.05, 4.0):
        slope = np.interp(mach, finner.tables.mach, f.slope)
        strips = -4.0 * slope * (d**2 + d**2 / 12.0) * 2.0 / (finner.ref_area * d**2)  # fins reach from d/2 to 3d/2
        ratio[mach] = rate_derivative(finner, mach, 2, 0.135) / strips
    assert 0.5 < ratio[0.05] < 0.7
    assert 0.9 < ratio[4.0] < 1.0


def test_basic_finner_pitch_damping(finner):
    """Cmq + Cma' about the CG at 5.5 diameters from the tip, DREV range (second-hand; repeated
    tests elsewhere scatter by 30 percent). Transonic data disagree among themselves."""
    measured = {1.832: -377.7, 2.375: -306.5, 2.718: -335.5, 3.147: -260.1}
    ours = [rate_derivative(finner, m, 1, 4.5 * 0.03) for m in measured]
    np.testing.assert_allclose(ours, list(measured.values()), rtol=0.15)


# -- Arcas Robin -------------------------------------------------------------------------------


@pytest.mark.parametrize("long, mach, slope, centre, tolerance", [
    (False, [1.5, 1.8, 2.3, 2.96, 3.96, 4.63], [13.43, 11.99, 9.89, 8.77, 7.73, 7.55], [78.2, 76.0, 72.2, 67.0, 60.7, 56.5], 0.06),
    (True, [1.8, 2.3, 2.96, 3.96, 4.63], [11.83, 10.04, 8.84, 8.09, 7.97], [77.4, 72.0, 66.2, 59.5, 55.5], 0.06),
    # Subsonic the flow separates from the 15 deg boattail under the fins, which this model does not know.
    (False, [0.6, 0.8, 0.95, 1.0, 1.2], [11.05, 9.92, 11.88, 15.79, 15.42], [74.7, 70.9, 76.5, 83.6, 85.2], 0.40),
])
def test_arcas_robin(long, mach, slope, centre, tolerance):
    """Slope fitted over +-4 deg and centre of pressure in percent of the length from the tip,
    NASA TN D-4013 and D-4014 (second-hand). A finned rocket with a boattail, supersonic: slope
    within 6 percent and centre within 3 percent of the length."""
    g = arcas_robin(long=long)
    model = build_aero(g)
    alpha = np.radians([-4.0, -2.0, 0.0, 2.0, 4.0])
    for m, s, x in zip(mach, slope, centre):
        cn = np.sign(alpha) * static_coefficients(model, m, np.abs(alpha), reynolds=ARCAS_REYNOLDS)["cn"]
        assert np.polyfit(alpha, cn, 1)[0] == pytest.approx(s, rel=tolerance), m
        cp = 100.0 * (1.0 - float(static_coefficients(model, m, 0.0)["z_cp"]) / g.length)
        assert cp == pytest.approx(x, abs=3.0 if tolerance < 0.1 else 8.5), m


def test_arcas_cant():
    """Rolling moment per degree of cant of all fins, TN D-4014 Fig. 14 (second-hand, +-0.01)."""
    model = build_aero(arcas_robin(cant=np.radians(2.0)))
    measured = {1.5: 0.1684, 1.8: 0.1722, 2.3: 0.1449, 2.96: 0.1152, 3.96: 0.0874, 4.63: 0.0721}
    ours = static_coefficients(model, np.array(list(measured)), 0.0)["cl"] / 2.0
    np.testing.assert_allclose(ours, list(measured.values()), rtol=0.05, atol=0.02)


def test_arcas_axial_force():
    """Axial force less that of the base, which the tunnel's sting disturbs."""
    model = build_aero(arcas_robin())
    measured = {0.6: 0.299, 0.8: 0.330, 0.9: 0.420, 0.95: 0.568, 1.0: 0.686, 1.2: 0.594, 1.5: 0.493, 1.8: 0.426, 2.3: 0.333, 2.96: 0.264,
                3.96: 0.206, 4.63: 0.185}
    mach = np.array(list(measured))
    base = drag_breakdown(model, mach)["base"]["base"]
    ours = static_coefficients(model, mach, 0.0, reynolds=ARCAS_REYNOLDS)["ca"] - base
    np.testing.assert_allclose(ours, list(measured.values()), rtol=0.08)


# -- other codes -------------------------------------------------------------------------------

#: OpenRocket 26.11-SNAPSHOT run on the same three designs at sea level: Mach, CD, slope per
#: radian, centre of pressure (m from the aft end).
OPENROCKET = {
    "small": [(0.3, 0.638, 14.90, 0.0694), (0.8, 0.819, 15.76, 0.0652), (1.0, 1.024, 15.89, 0.0629),
              (1.5, 0.864, 12.78, 0.0697), (2.0, 0.758, 8.96, 0.0910)],
    "slender": [(0.3, 0.630, 17.74, 0.3848), (0.8, 0.722, 18.59, 0.3703), (1.0, 0.864, 19.21, 0.3545),
                (1.5, 0.696, 17.63, 0.3464), (2.0, 0.594, 11.70, 0.4603)],
    "finless": [(0.3, 0.334, 2.00, 0.9933), (0.8, 0.475, 2.00, 0.9933), (1.0, 0.685, 2.00, 0.9933),
                (1.5, 0.638, 2.00, 0.9933), (2.0, 0.528, 2.00, 0.9933)],
}


def openrocket_design(name):
    if name == "small":
        lug = DragItem("lug", "launch_lug", 0.15, np.pi * 0.007**2 / 4, None, 0.035, (0.016, 0.0), 0.005, 0.007)
        fins = fin_set(3, 0.0508, 0.0508, 0.03, 0.0254, 0.0125, thickness=0.002, section="rounded", roughness=60e-6)
        return rocket(0.1, 0.025, 0.3, [fins], items=[lug], roughness=60e-6)
    if name == "slender":
        return rocket(0.5, 0.098, 1.9, [fin_set(4, 0.25, 0.10, 0.11, 0.12, 0.049, thickness=0.0048)])
    return rocket(0.25, 0.18, 0.91, shape="conical", roughness=60e-6)


@pytest.mark.parametrize("name", list(OPENROCKET))
def test_against_openrocket(name):
    """Subsonic, both agree on the slope within 6 percent and on drag within 25.

    The known disagreements, and why this model keeps its own answer:

    * centre of pressure 0.2 to 0.45 diameters further aft at low speed: noses are not slender and
      fins lift the body beside them, neither of which Barrowman's equations have;
    * slope at Mach 2, higher here by half: OpenRocket sums the pressure of one fin face, half of
      linear theory's 4 / beta, and gives bodies 2 per radian at any speed. The Basic Finner and
      the Arcas Robin side with this model;
    * drag at Mach 0.8, up to 25 percent lower here: base drag 0.12 + 0.13 M^2 and the early drag
      rise of noses and round edges there exceed Hart's free flights and the sting-free tests.
    """
    g = openrocket_design(name)
    mach, cd, slope, centre = np.array(OPENROCKET[name]).T
    c = static_coefficients(build_aero(g), mach, 0.0)
    np.testing.assert_allclose(c["cn_alpha"][:2], slope[:2], rtol=0.06)
    np.testing.assert_allclose(c["ca"], cd, rtol=0.25)
    np.testing.assert_allclose(c["ca"][[0, 3, 4]], cd[[0, 3, 4]], rtol=0.15)
    aft = (centre - c["z_cp"]) / g.ref_diameter
    if name == "finless":
        assert 0.4 < aft[0] < 0.5 and c["cn_alpha"][4] == pytest.approx(1.62 * slope[4], rel=0.03)
    else:
        assert -0.3 < aft[0] < -0.2 and np.abs(aft).max() < 0.42
        assert 1.4 < c["cn_alpha"][4] / slope[4] < 1.65


@pytest.mark.parametrize("shape, slope, centre", [("small", 0.07, 0.06), ("slender", 0.07, 0.06), ("finless", 0.07, 0.1)])
def test_against_the_panel_method(shape, slope, centre):
    """Three-dimensional potential flow on the real shape, written separately (``aero.panel``).
    It has no boundary layer and stops the lift on the body at the base, so it reads 5 to 6
    percent lower; the centres of pressure agree within a tenth of a diameter."""
    from ember_sim.aero.panel import PanelSystem

    g = openrocket_design(shape)
    alpha = np.radians(1.0)
    flow = PanelSystem(g, 0.0, 1200).solve(alpha)
    b = stability_breakdown(build_aero(g), 0.0)["total"]
    assert b["cn_alpha"][0] == pytest.approx(flow.cn / alpha, rel=slope)
    assert b["z_cp"][0] == pytest.approx(flow.cm / flow.cn * g.ref_diameter, abs=centre * g.ref_diameter)
