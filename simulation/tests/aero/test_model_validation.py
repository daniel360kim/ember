"""Whole vehicles: wind tunnels, ballistic ranges, Barrowman's hand calculations, OpenRocket and
the panel method. Tolerances are what the model achieves, not what one would wish."""

from dataclasses import replace

import numpy as np
import pytest
from test_model_shapes import ARCAS_REYNOLDS, INCH, arcas_robin, basic_finner, fin_set, loads, rocket

from ember_sim.aero import build_aero, centre_doubt, drag_breakdown, flow, side_force_doubt, stability_breakdown, static_coefficients
from ember_sim.aero.panel import PanelSystem
from ember_sim.geometry import build_geometry
from ember_sim.geometry.model import DragItem, VehicleGeometry
from ember_sim.spec.vehicle import AeroOptions
from ember_sim.validation import campaign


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


def test_basic_finner_axial_force(finner):
    """DREV range fits from Mach 1.08 to 3.15 (second-hand), within 6 percent.

    The model's square fins are taken out and the real ones put in by hand: single wedges, 8 percent
    thick at the blunt trailing edge, whose faces have Ackeret's drag (t/c)^2 / beta, and whose leading
    edge is a cylinder of radius 0.004 d under two thirds of the stagnation pressure. That edge is 4 to
    13 percent of the total; without it the sum reads 6 to 16 percent low. A model in a range is also as cold as
    the air, not as hot as the model of an insulated wall says, which raises its friction by Eckert's reference
    temperature. Cones flown in such a range stayed laminar beyond the length of this nose (AEDC, second-hand)."""
    mach = np.array([1.077, 1.293, 1.832, 2.375, 2.718, 3.147])
    measured = np.array([0.863, 0.731, 0.585, 0.484, 0.435, 0.373])
    reynolds = np.array([7.15, 8.63, 12.2, 15.73, 17.8, 21.05]) * 1e6 / 10.0      # on the diameter
    parts, calibres = drag_breakdown(finner, mach), 4.0 / np.pi                    # d^2 over the reference area
    square = parts["fins"]["pressure"]
    body = static_coefficients(finner, mach, 0.0, reynolds=reynolds)["ca"] - square
    trailing = 4 * 0.08 * calibres * np.interp(mach, [1.0, 1.1, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0, 4.0], [0.50, 0.50, 0.45, 0.365, 0.30, 0.22, 0.16, 0.12, 0.07])
    faces = 4 * calibres * 0.08**2 / np.sqrt(mach**2 - 1.0 + 1.3 * 0.08 ** (2 / 3))
    leading = 4 * 0.008 * calibres * flow.stagnation_cp(mach) * 2.0 / 3.0
    insulated, cold = (0.5 * (1.0 + wall) + 0.22 * 0.178 * mach**2 for wall in (1.0 + 0.178 * mach**2, 1.0))
    walls = ((insulated / cold) ** 0.65 - 1.0) * sum(p["friction"] for p in parts.values())
    np.testing.assert_allclose(body + trailing + faces + leading + walls, measured, rtol=0.06)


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
    # Below Mach 1 the fins carry less than theory says, from dead air over the boattail and from their sharp
    # section, of which the model has a part; at Mach 1 they suddenly carry more.
    (False, [0.6, 0.8, 0.9, 0.95, 1.0, 1.2], [11.05, 9.92, 10.22, 11.88, 15.79, 15.42], [77.1, 74.5, 74.9, 77.3, 81.5, 81.8], 0.24),
    (True, [0.6, 0.8, 0.9, 1.2], [11.17, 10.64, 11.80, 15.15], [77.4, 76.1, 76.5, 81.1], 0.17),
])
def test_arcas_robin(long, mach, slope, centre, tolerance):
    """Slope and centre of pressure in percent of the length from the tip, both fitted over +-4 deg up to Mach 1.2, NASA TN D-4013
    and D-4014 (second-hand). A finned rocket with a boattail, supersonic: slope within 6 percent and centre within 3
    percent of the length."""
    g = arcas_robin(long=long)
    model = build_aero(g)
    alpha = np.radians([-4.0, -2.0, 0.0, 2.0, 4.0])
    for m, s, x in zip(mach, slope, centre):
        c = static_coefficients(model, m, np.abs(alpha), reynolds=ARCAS_REYNOLDS)
        force, moment = (np.polyfit(alpha, np.sign(alpha) * c[k], 1)[0] for k in ("cn", "cm"))
        assert force == pytest.approx(s, rel=tolerance), m
        cp = 100.0 * (1.0 - moment / force * g.ref_diameter / g.length)
        assert cp == pytest.approx(x, abs=3.0 if tolerance < 0.1 else 3.5), m


def plain_missile(fineness, nose, *fin, count=4, ahead=0.0, **shape) -> VehicleGeometry:
    """An ogive, a tube and thin double-wedge fins (root, tip, span, sweep), polished, in units of the body diameter."""
    fins = [fin_set(count, *fin, 0.5, ahead=ahead, thickness=0.04 * fin[0], section="double_wedge", roughness=2e-5)] if fin else []
    return rocket(nose, 1.0, fineness - nose, fins, roughness=2e-5, **shape)


def cranfield(span: float = 1.7) -> VehicleGeometry:
    """A 60 mm rocket with four plate fins (span in inches) that reach 30 mm past its base (K. D. Harris and G. G. Appleby, College of
    Aeronautics Note 29, 1955, second-hand). Its nose is drawn there but not dimensioned; this one gives the same side view."""
    fins = [fin_set(4, 3.25 * INCH, (3.25 - span) * INCH, span * INCH, span * INCH, 1.175 * INCH, ahead=-1.17 * INCH, thickness=0.048 * INCH)]
    return rocket(7.0 * INCH, 2.35 * INCH, 12.81 * INCH, fins if span else [])


#: Slope and centre of pressure (diameters from the tip) of tunnel models by Mach number, fitted up to 4 deg if not told otherwise,
#: second-hand, with the Reynolds number on the diameter. B3 and B4 with their fins F are from AEDC-TR-75-125; the parabola has the curvature of B3's secant ogive.
#: A pair of fins across the flow stands 2.4 diameters ahead of the base of the missile in NASA TM-2001-210652.
FINS_ON_A_TUBE = {
    "B3 F15": (plain_missile(10.0, 2.0, 1.249, 0.624, 0.469, 0.624, shape="parabolic", parameter=0.64), 1.1e6, {0.59: (6.30, 6.56)}),
    "B4 F13": (plain_missile(9.5, 2.5, 1.0, 0.5, 0.75, 0.5), 7.2e5, {0.80: (9.75, 7.35), 0.85: (9.85, 7.39), 0.92: (9.21, 7.38)}),
    "B4 F16": (plain_missile(9.5, 2.5, 0.75, 0.75, 0.75, 0.0), 7.2e5, {0.80: (8.75, 7.17), 0.85: (8.87, 7.21), 0.92: (8.85, 7.30)}),
    "fin 12": (plain_missile(12.0, 3.0, 2.0, 1.0, 1.5, 1.0, count=2, ahead=2.4), 6.7e5, {0.60: (25.8, 7.95), 0.90: (28.6, 7.96)}),
    "fin 8": (plain_missile(12.0, 3.0, 2.0, 3e-4, 1.0, 2.0, count=2, ahead=2.4), 6.7e5, {0.60: (12.9, 7.70), 0.90: (13.8, 7.79)}),
    "Cranfield": (cranfield(), 1.6e5, {0.118: (8.37, 6.37)}),
    "Cranfield, 1.2 in": (cranfield(1.2), 1.6e5, {0.118: (6.60, 5.83)}),
    "Cranfield, 0.83 in": (cranfield(0.83), 1.6e5, {0.118: (4.87, 5.03)}),
    "Basic Finner": (basic_finner(), 7e5, {0.05: (13.9, 8.09), 0.5: (15.0, 8.14), 0.78: (16.1, 8.31), 0.92: (18.1, 8.36)}),
}
NO_FINS = {
    "B3": (plain_missile(10.0, 2.0, shape="parabolic", parameter=0.64), 1.1e6, {0.59: (2.50, 2.60)}),
    "B4": (plain_missile(9.5, 2.5), 7.2e5, {0.80: (2.57, 2.78), 0.92: (2.65, 2.89)}),
    "12 long": (plain_missile(12.0, 3.0), 6.7e5, {0.60: (2.46, 2.88), 0.90: (2.59, 3.05)}),
    "Cranfield": (cranfield(0.0), 1.6e5, {0.118: (2.01, 1.46)}),
}
FINS_ON_A_BOATTAIL = {
    "Arcas Robin": (arcas_robin(), ARCAS_REYNOLDS, {0.6: (11.05, 14.03), 0.8: (9.92, 13.56), 0.9: (10.22, 13.63), 0.95: (11.88, 14.07)}),
    "Arcas Robin, up to 2 deg": (arcas_robin(), ARCAS_REYNOLDS, {0.6: (np.nan, 13.72), 0.8: (np.nan, 12.92), 0.9: (np.nan, 13.07), 0.95: (np.nan, 13.92)}),
    "Arcas Robin, long": (arcas_robin(long=True), ARCAS_REYNOLDS, {0.6: (11.17, 18.40), 0.8: (10.64, 18.09), 0.9: (11.80, 18.19)}),
}


def off_the_tunnel(rockets) -> dict[str, np.ndarray]:
    """Relative error of the slope and error of the centre of pressure in diameters, by rocket (2, M)."""
    out = {}
    for name, (g, reynolds, readings) in rockets.items():
        alpha, across = np.radians(np.linspace(0.0, 2.0 if "2 deg" in name else 4.0, 5)), 0.5 * np.pi if name.startswith("fin ") else 0.0
        c = static_coefficients(build_aero(g), np.array(list(readings))[:, None], alpha, phi=across, reynolds=reynolds)
        slope, centre = np.array(list(readings.values())).T
        force, moment = c["cn"] @ alpha, c["cm"] @ alpha
        out[name] = np.stack([force / (alpha @ alpha) / slope - 1.0, g.length / g.ref_diameter - moment / force - centre])
    return out


def test_finned_rockets_without_a_boattail_below_mach_one():
    """The panel method, without a boundary layer, agrees with this model (``test_against_the_panel_method``) and so with these tunnels:
    nothing takes lift from fins on a cylinder. The square fins F16 have 15 percent less than either says; nobody knows why."""
    errors = off_the_tunnel(FINS_ON_A_TUBE)
    assert all(np.abs(e[0]).max() < (0.16 if name == "B4 F16" else 0.12) for name, e in errors.items())
    slope = np.concatenate([e[0] for name, e in errors.items() if name != "B4 F16"])
    assert np.sqrt(np.mean(slope**2)) < 0.06 and abs(slope.mean()) < 0.03


@pytest.mark.parametrize("rockets, most", [(FINS_ON_A_TUBE, 0.25), (FINS_ON_A_BOATTAIL, 1.35), (NO_FINS, 0.65)])
def test_doubt_of_the_centre_of_pressure(rockets, most):
    """Measured centres lie about as far from the model as ``centre_doubt`` says, on the root mean square and at most."""
    off = {name: e[1] for name, e in off_the_tunnel(rockets).items()}
    doubts = {centre_doubt(g) for g, *_ in rockets.values()}
    every = np.concatenate(list(off.values()))
    assert len(doubts) == 1 and np.sqrt(np.mean(every**2)) == pytest.approx(doubts.pop(), rel=0.25)
    assert np.abs(every).max() < most


def test_doubt_of_the_side_force():
    """The same for ``side_force_doubt``: slopes of rockets with fins, which fly nearly straight, and the force on bodies without
    fins at 9 to 26 deg, which a slow one meets in every gust."""
    bodies = [t for t in campaign.STEEP if not build_geometry(t.spec.stages).geometry.fins]
    found = [([g for g, *_ in rockets.values()], [e[0] for e in off_the_tunnel(rockets).values()]) for rockets in (FINS_ON_A_TUBE, FINS_ON_A_BOATTAIL)]
    found.append(([build_geometry(t.spec.stages).geometry for t in bodies], [campaign._ember_at_an_angle(t)["force"] / t.force - 1.0 for t in bodies]))
    for shapes, errors in found:
        doubts, every = {side_force_doubt(g) for g in shapes}, np.concatenate(errors)
        assert len(doubts) == 1 and np.sqrt(np.nanmean(every**2)) == pytest.approx(doubts.pop(), rel=0.25)


@pytest.mark.parametrize("mach", [0.0, 0.6])
def test_fins_ahead_of_a_steep_boattail(mach):
    """Calisto, whose fins end a fifth of a diameter ahead of an 18 deg boat-tail, against the panel method. Potential flow
    gives such a rocket the centre of pressure of this model within 0.15 diameters, and aft of it: the static margin is
    no artefact of the fins' lift on the body beside them. RocketPy leaves that lift out and has it 1.4 calibres smaller."""
    fins = fin_set(4, 0.12, 0.04, 0.1, 0.08, 0.0635, ahead=0.085)
    slope, further_aft = against_panels(rocket(0.5583, 0.127, 1.9147, [fins], shape="haack", boattail=(0.06, 0.087)), mach)
    assert slope == pytest.approx(1.0, abs=0.05)
    assert -0.15 < further_aft < 0.02


@pytest.mark.parametrize("name, force, centre", [
    ("Body B3, laminar", 0.07, None), ("Ogive of TM X-3128, laminar", 0.14, None), ("Cranfield body", 0.35, None), ("Three bodies, turbulent", 0.05, None),
    ("Arcas Robin without fins, 2 lengths", 0.15, 0.6), ("Cranfield rocket", 0.115, 0.22), ("Hobby rocket, 44 mm", 0.20, None), ("Arcas Robin, 2 lengths", 0.11, 0.75),
])
def test_rockets_and_bodies_at_5_to_26_degrees(name, force, centre):
    """Normal force and centre of pressure below Mach 1 within ``force`` and ``centre`` calibres root mean square. With the drag of a long
    cylinder from the nose on, the first three were off by 24, 18 and 56 percent: a laminar wake has to build up along the body.
    Between Reynolds numbers of 1.6 and 4.5e5, where separation turns turbulent, tunnels disagree by a factor of two and
    the model reads up to 45 percent high. The vortices of the body take lift from the fins; without them the centres of the
    Arcas Robin are 1.05 calibres off, too far aft. At roll 0 and beyond 12 deg they still are, because its fins stall sooner than this model says."""
    tests = [t for t in campaign.STEEP if t.name == name]
    ours = [campaign._ember_at_an_angle(t) for t in tests]
    ratio = np.concatenate([c["force"] / t.force for t, c in zip(tests, ours)])
    assert np.sqrt(np.mean((ratio - 1.0) ** 2)) < force
    if centre:
        off = np.concatenate([c["centre"] - t.centre for t, c in zip(tests, ours)])
        assert np.sqrt(np.mean(off**2)) < centre


def test_body_vortices_act_in_slender_flow_only(finner):
    """They grow with the square of the incidence and are gone when the air comes from the side, where nothing
    trails toward the fins. In tail-first flight the fins are ahead of them."""
    free = build_aero(basic_finner())
    free.vortex_wash.zero_()
    alpha = np.radians([0.5, 15.0, 85.0, 165.0])
    with_them, without = (static_coefficients(m, 0.1, alpha)["cn"] for m in (finner, free))
    assert with_them[0] == pytest.approx(without[0], rel=2e-3)
    assert 0.9 < with_them[1] / without[1] < 0.98
    assert with_them[2] == pytest.approx(without[2], rel=5e-3)
    assert with_them[3] == without[3]


def test_arcas_cant():
    """Rolling moment per degree of cant of all fins, TN D-4014 Fig. 14 (second-hand, +-0.01)."""
    model = build_aero(arcas_robin(cant=np.radians(2.0)))
    measured = {1.5: 0.1684, 1.8: 0.1722, 2.3: 0.1449, 2.96: 0.1152, 3.96: 0.0874, 4.63: 0.0721}
    ours = static_coefficients(model, np.array(list(measured)), 0.0)["cl"] / 2.0
    np.testing.assert_allclose(ours, list(measured.values()), rtol=0.05, atol=0.02)


def test_arcas_axial_force():
    """Axial force less that of the base, which the tunnel's sting disturbs. Grit behind the tip tripped the boundary layer."""
    model = build_aero(arcas_robin(), AeroOptions(laminar_fraction=0.0))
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
    g = openrocket_design(shape)
    alpha = np.radians(1.0)
    flow = PanelSystem(g, 0.0, 1200).solve(alpha)
    b = stability_breakdown(build_aero(g), 0.0)["total"]
    assert b["cn_alpha"][0] == pytest.approx(flow.cn / alpha, rel=slope)
    assert b["z_cp"][0] == pytest.approx(flow.cm / flow.cn * g.ref_diameter, abs=centre * g.ref_diameter)


def against_panels(g, mach=0.0):
    """Slope over that of the panel method, and how much further aft the centre of pressure lies, in
    diameters. Both average over two roll angles, which is exact for rings of three or more fins."""
    alpha = np.radians(1.0)
    system = PanelSystem(g, mach, 1100)
    flows = [system.solve(alpha, phi) for phi in (0.0, np.pi / 2)]
    cn, cm = (sum(getattr(f, name) for f in flows) for name in ("cn", "cm"))
    b = stability_breakdown(build_aero(g), mach)["total"]
    return b["cn_alpha"][0] * 2.0 * alpha / cn, cm / cn - b["z_cp"][0] / g.ref_diameter


@pytest.mark.parametrize("aft, mach", [(0.95, 0.0), (0.9, 0.7), (0.75, 0.0)])
def test_fins_on_a_mild_taper(aft, mach):
    """On a tail that narrows at 1 to 6 deg the flow stays attached and the fins work as on a cylinder.
    Taking the body to end where it narrows by 2 percent cost up to 22 percent of the slope."""
    d = 0.1
    fins = fin_set(4, d, 0.5 * d, d, 0.5 * d, 0.5 * d * (aft + (1.0 - aft) * 1.05 / 1.2), ahead=0.05 * d, thickness=0.002)
    slope, further_aft = against_panels(rocket(3 * d, d, 8 * d, [fins], boattail=(1.2 * d, aft * d)), mach)
    assert slope == pytest.approx(1.0, abs=0.06)
    assert further_aft == pytest.approx(0.0, abs=0.12)


def staged(count=3, *, gap=2.0, ahead=1.0, turn=0.0, cant=0.0):
    """Two fin sets, ``gap`` diameters apart, the front one with ``ahead`` times the span of the rear one."""
    d = 0.1
    rear, front = (fin_set(count, 1.5 * d, 0.75 * d, span * d, 0.75 * d, 0.5 * d, thickness=0.002, ahead=forward * d)
                   for span, forward in ((1.0, 0.0), (ahead, 1.5 + gap)))
    front.name, front.rotation, front.cant = "front", np.radians(turn), np.radians(cant)
    return rocket(3 * d, d, 12 * d, [rear, front])


@pytest.mark.parametrize("options", [{}, {"gap": 0.5}, {"count": 4, "turn": 45.0}, {"count": 4, "ahead": 0.5}, {"ahead": 1.4}])
def test_fins_behind_others_fly_in_their_wake(options):
    """Two stages, canards: in line, close together, turned against each other, of different size. Adding
    the sets up as if each flew alone puts the slope 18 to 61 percent too high and the centre of pressure
    0.5 to 1.6 diameters too far aft: stable on paper only. OpenRocket does so."""
    slope, further_aft = against_panels(staged(**options))
    assert slope == pytest.approx(1.0, abs=0.12)
    assert further_aft == pytest.approx(0.0, abs=0.2)


@pytest.mark.parametrize("sweeps", [(1.6,), (0.0, 1.6), (1.6, 0.0)])
def test_swept_fins_and_wakes(sweeps):
    """The centroid of a strongly swept fin lies behind its own root chord. It is still no fin behind
    itself, and one behind others only where its trailing edge has passed theirs. Sweeps in root
    chords, of one set and of the rear and the front one of two."""
    d = 0.1
    sets = [fin_set(3, d, 0.6 * d, d, sweep * d, 0.5 * d, ahead=(1.3 + 3.5 * k) * d, thickness=0.002) for k, sweep in enumerate(sweeps)]
    slope, further_aft = against_panels(rocket(3 * d, d, 10 * d, sets))
    assert slope == pytest.approx(1.0, abs=0.1)
    assert further_aft == pytest.approx(0.0, abs=0.2)


@pytest.mark.parametrize("canards", [False, True])
def test_two_opposed_fins_steer(canards):
    """Two of four tail fins, or two canards ahead of them, set at 2 deg to push the same way: force and
    moment about the aft end against the panel method."""
    d, a = 0.1, np.radians(2.0)
    size, ahead = (0.7, 6.0 * d) if canards else (1.0, 0.0)

    def fin(angle, cant, scale=1.0, ahead=0.0):
        return fin_set(1, 1.2 * d * scale, 0.6 * d * scale, d * scale, 0.6 * d * scale, 0.5 * d, ahead=ahead, thickness=0.002,
                       rotation=angle, cant=cant)

    tail = [fin(k * np.pi / 2, 0.0) for k in ((0, 1, 2, 3) if canards else (1, 3))]
    g = rocket(3 * d, d, 10 * d, [*tail, fin(0.0, a, size, ahead), fin(np.pi, -a, size, ahead)])
    panel, ours = PanelSystem(g, 0.0, 1100).solve(0.0, np.pi / 2), static_coefficients(build_aero(g), 0.02, 0.0, phi=np.pi / 2)
    alone = 0.13 if canards else 0.27                                      # force of the pair without fins behind it
    assert float(ours["cn"]) == pytest.approx(panel.cn, abs=0.1 * alone)
    assert float(ours["cm"]) == pytest.approx(panel.cm, rel=0.08)


@pytest.mark.parametrize("options", [{}, {"ahead": 0.5, "turn": 10.0}])
def test_canards_lose_their_roll_control_to_the_fins_behind(options):
    """The wake of canted canards turns the tail fins the other way. With canards smaller than the fins it
    meets them near the root, where a push rolls the rocket less (panel method, within a quarter)."""
    g = staged(4, gap=4.0, cant=2.0, **options)
    front = replace(g, fins=g.fins[1:])
    ours = [float(static_coefficients(build_aero(x), 0.02, 0.0)["cl"]) for x in (front, g)]
    panel = [PanelSystem(x, 0.0, 1100).solve(0.0).cl for x in (front, g)]
    assert ours[0] == pytest.approx(panel[0], rel=0.06)
    assert ours[1] - ours[0] == pytest.approx(panel[1] - panel[0], rel=0.25)
    assert ours[1] < 0.35 * ours[0]


def test_wakes_leave_the_fins_behind_as_the_incidence_grows():
    """Rectangular fins in line behind equal ones at Mach 1.62 keep 0.06 to 0.28 of their lift near zero
    incidence and more as it grows; turned by 45 deg they keep 0.62 to 0.84 (C. E. Grigsby, NACA RM L51J15
    and L52H05, second-hand). Body and span are those of the models and the gap is in the middle of those
    tested; their chord is not known here and taken as 0.8 in."""
    d = 0.7 * INCH
    chord, span = 0.8 * INCH, 0.65 * INCH

    def normal_force(*sets):
        return static_coefficients(build_aero(rocket(3 * d, d, 9.0 * INCH - 3 * d, sets)), 1.62, np.radians([0.5, 4.0, 8.0, 12.0]))["cn"]

    def fins(ahead=0.0, turn=0.0):
        return fin_set(4, chord, chord, span, 0.0, 0.5 * d, ahead=ahead, thickness=5e-4, rotation=np.radians(turn))

    body, alone = normal_force(), normal_force(fins())
    kept = {}
    for turn in (0.0, 45.0):
        front = fins(chord + 4.0 * d, turn)
        kept[turn] = (normal_force(front, fins()) - normal_force(front)) / (alone - body)
    assert 0.06 < kept[0.0][0] < 0.28 and 0.62 < kept[45.0][0] < 0.84
    np.testing.assert_allclose(kept[0.0], [0.28, 0.47, 0.72, 0.85], atol=0.16)
