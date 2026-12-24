"""Axial-force build-up against exact flows, measurements and other codes, part by part."""

import numpy as np
import pytest
from scipy.optimize import brentq
from test_model_shapes import INCH, basic_finner, fin_set, model_rocket, nose_radius, rocket

from ember_sim.aero import drag_breakdown, flow, stability_breakdown, static_coefficients
from ember_sim.aero.build import build_aero
from ember_sim.aero.drag import boattail, laminar_friction, skin_friction
from ember_sim.aero.body import body_aero
from ember_sim.geometry.model import BodySegment, DragItem, VehicleGeometry
from ember_sim.spec.vehicle import AeroOptions


def of(breakdown, name, kind):
    return breakdown[name][kind]


# -- friction ----------------------------------------------------------------------------------


@pytest.mark.parametrize("reynolds", [3e5, 1e7, 1e9])
def test_smooth_turbulent_plate(reynolds):
    """Karman-Schoenherr, 0.242 / sqrt(cf) = log10(Re cf), solved separately."""
    exact = brentq(lambda c: 0.242 / np.sqrt(c) - np.log10(reynolds * c), 1e-4, 2e-2)
    assert skin_friction(reynolds, 0.0) == pytest.approx(exact, rel=1e-3)


def test_laminar_plate():
    assert laminar_friction(1e6) == pytest.approx(1.328e-3, rel=1e-6)
    assert skin_friction(3e3, 0.0) == pytest.approx(1.328 / np.sqrt(3e3)), "too slow for turbulence"


def small_body(**options) -> float:
    """Axial force coefficient of a 22 mm ogive-cylinder, 7 diameters long, at 58 m/s."""
    g = rocket(0.044, 0.022, 0.110, roughness=1e-6)
    return float(static_coefficients(build_aero(g, AeroOptions(**options)), 0.17, 0.0, reynolds=8.3e4)["ca"])


def test_a_small_body_held_by_magnets():
    """Total drag without any support, on a scale of model rockets: 0.26 smooth and 0.29 with a trip wire (R. I. Henderson,
    thesis, Southampton, 1976, second-hand). The nose, not given there, is taken as that of the Army-Navy spinner."""
    assert small_body() == pytest.approx(0.26, abs=0.01)
    assert small_body(laminar_fraction=0.0) == pytest.approx(0.29, abs=0.015)


def test_laminar_flow_ends_at_a_fraction_or_with_speed_and_paint():
    """All laminar is Blasius's friction on the whole skin. Left to itself the layer is laminar on a smooth nose, as far as the
    joint with the tube, and shorter the faster the rocket is; rough paint trips it at the tip."""
    def friction(speed, roughness=1e-6, **options):
        g = rocket(0.5, 0.1, 1.5, roughness=roughness)
        return sum(of(drag_breakdown(build_aero(g, AeroOptions(**options)), speed / 340.294), n, "friction")[0] for n in ("nose", "tube"))

    g = rocket(0.5, 0.1, 1.5)
    skin = sum(np.trapezoid(2.0 * np.pi * s.r, s.z) for s in g.segments) / g.ref_area
    form = 1.0 + 1.5 / 20.0**1.5 + 0.0025 * 20.0
    assert friction(60.0, laminar_fraction=1.0) == pytest.approx(form * skin * 1.328 / np.sqrt(2.0 * 60.0 / 1.4607e-5), rel=0.01)

    def saved(speed, roughness=1e-6):
        return 1.0 - friction(speed, roughness) / friction(speed, roughness, laminar_fraction=0.0)

    assert 0.15 < saved(60.0) < 0.19, "the nose is 19 percent of the skin and has a quarter of the friction there"
    assert saved(60.0) > saved(120.0) > saved(240.0) > 0.01
    assert saved(60.0, 60e-6) > 0.1 and saved(250.0, 60e-6) == pytest.approx(0.0, abs=1e-3)


def rough_plate(reynolds: float, grain: float) -> float:
    """Mean friction from the momentum integral with Coles' law of the wake (kappa 0.41, B 5.0,
    Pi 0.55) and Cebeci and Bradshaw's shift for sand grains. Unit length and speed."""
    kappa, pi, nu = 0.41, 0.55, 1.0 / reynolds

    def shift(k_plus):
        log = np.log(max(k_plus, 1e-6))
        return max(log / kappa - 3.5, 0.0) * np.sin(np.clip(0.4258 * (log - 0.811), 0.0, np.pi / 2))

    def half_cf(theta):
        def mismatch(lam):
            shape = (1 + pi) / (kappa * lam) - (2 + 3.179 * pi + 1.5 * pi**2) / (kappa * lam) ** 2
            return np.log(theta / shape / lam / nu) / kappa + 5.0 + 2 * pi / kappa - shift(grain / lam / nu) - lam
        return 1.0 / brentq(mismatch, 6.9, 60.0) ** 2

    x = np.geomspace(max(3e4 / reynolds, 30.0 * grain), 1.0, 120)
    theta = 0.036 * x[0] * (x[0] * reynolds) ** -0.2
    for a, b in zip(x[:-1], x[1:]):
        theta += (b - a) * half_cf(theta + 0.5 * (b - a) * half_cf(theta))
    return 2.0 * theta


@pytest.mark.parametrize("reynolds, grain", [(1.4e6, 1.5e-4), (3e6, 3e-4), (1e7, 2e-5), (4e7, 8e-5), (2e8, 3e-4)])
def test_rough_plate(reynolds, grain):
    """From the first effect of the grains (k+ about 8) to fully rough (k+ about 1000)."""
    assert skin_friction(reynolds, 0.0, grain) == pytest.approx(rough_plate(reynolds, grain), rel=0.04)


def test_compressibility_of_friction():
    """Hoerner's (1 + 0.15 M^2)^-0.58 on a smooth wall; on a fully rough one the density of the
    hot air at the grains, 1 / (1 + 0.178 M^2)."""
    assert skin_friction(1e7, 2.0) / skin_friction(1e7, 0.0) == pytest.approx(1.6**-0.58, rel=0.01)
    assert skin_friction(1e9, 2.0, 1e-3) / skin_friction(1e9, 0.0, 1e-3) == pytest.approx(1.0 / 1.712, rel=0.01)


# -- noses, boattails, base --------------------------------------------------------------------


@pytest.mark.parametrize("mach", [1.5, 2.0, 3.0])
def test_cone_wave_drag_is_taylor_maccoll(mach):
    """On a cone the pressure is uniform, so its coefficient is the drag coefficient. The known
    value for 10 deg at Mach 2 is 0.1043 (Sims, NASA SP-3004; from memory)."""
    g = basic_finner()
    p, _, _ = flow.cone_flow(mach, np.radians(10.0))
    exact = (p - 1.0) / (0.7 * mach**2)
    assert of(drag_breakdown(build_aero(g), mach), "nose", "pressure")[0] == pytest.approx(exact, rel=0.01)
    if mach == 2.0:
        assert exact == pytest.approx(0.1043, abs=5e-4)


@pytest.mark.parametrize("shape, parameter, measured", [
    ("conical", 0.0, {1.2: 0.1378, 1.5: 0.1136, 1.8: 0.1044}),
    ("power", 0.75, {1.2: 0.1090, 1.5: 0.0932, 1.8: 0.0847}),
    ("power", 0.5, {1.2: 0.0800, 1.5: 0.0856, 1.8: 0.0885}),
    ("parabolic", 1.0, {1.2: 0.1161, 1.5: 0.1078, 1.8: 0.1062}),
    ("parabolic", 0.75, {1.2: 0.1036, 1.5: 0.0820, 1.8: 0.0797}),
    ("haack", 0.0, {1.2: 0.0758, 1.5: 0.0893, 1.8: 0.0869}),
    ("haack", 1.0 / 3.0, {1.2: 0.1002, 1.5: 0.1156, 1.8: 0.1155}),
    ("elliptical", 0.0, {1.2: 0.1110, 1.5: 0.1509, 2.0: 0.1576}),
])
def test_noses_in_free_flight(shape, parameter, measured):
    """Pressure drag of fineness-3 noses flown by Stoney, NASA TR R-100, Fig. 12 (second-hand):
    within 15 percent from Mach 1.5, and within 20 at 1.2, where one mean drag rise serves all shapes."""
    model = build_aero(rocket(0.3, 0.1, 0.8, shape=shape, parameter=parameter))
    mach, flown = np.array(list(measured)), np.array(list(measured.values()))
    error = of(drag_breakdown(model, mach), "nose", "pressure") / flown - 1.0
    assert np.abs(error[1:]).max() < 0.15 and abs(error[0]) < 0.21


def test_nose_drag_rises_smoothly_through_mach_one():
    """Nothing to speak of below the drag rise for a pointed ogive; no jumps for any shape."""
    mach = np.linspace(0.0, 3.0, 241)
    for shape, parameter in (("ogive", 0.0), ("conical", 0.0), ("elliptical", 0.0), ("haack", 0.0)):
        nose = of(drag_breakdown(build_aero(rocket(0.3, 0.1, 0.8, shape=shape, parameter=parameter)), mach), "nose", "pressure")
        assert np.all(nose >= 0.0) and np.abs(np.diff(nose)).max() < 0.02
        if shape != "conical":
            assert nose[mach < 0.8].max() < 0.02


@pytest.mark.parametrize("length, aft, tolerance, measured", [
    (0.599, 0.937, 0.2, {0.3: 0.0108, 0.6: 0.0119, 0.8: 0.0137}),
    (0.985, 0.653, 0.2, {0.3: 0.0407, 0.6: 0.0494, 0.8: 0.0586}),
    (1.07, 0.700, 0.35, {0.6: 0.031, 0.8: 0.038, 1.1: 0.105, 1.28: 0.087}),
    (2.0, 0.506, 0.25, {1.91: 0.056}),
    (0.52, 0.700, 0.18, {0.6: 0.065, 0.8: 0.094, 0.9: 0.123, 1.0: 0.178, 1.1: 0.217, 1.2: 0.195}),
    (0.765, 0.59, 0.13, {0.6: 0.067, 0.8: 0.110, 0.9: 0.178, 0.95: 0.204, 1.0: 0.249, 1.2: 0.223, 1.3: 0.199}),
    (0.560, 0.70, 0.21, {0.6: 0.071, 0.8: 0.114, 0.9: 0.155, 0.95: 0.186, 1.0: 0.212, 1.2: 0.208, 1.3: 0.180}),
    (0.563, 0.59, 0.19, {0.6: 0.084, 0.8: 0.142, 0.9: 0.163, 0.95: 0.187, 1.2: 0.246, 1.3: 0.217}),
])
def test_boattail_surface_drag(length, aft, tolerance, measured):
    """Cones of 3, 10, 8, 7, 16, 15, 15 and 20 deg behind a cylinder (Compton, NASA TN D-6789; Cubbage,
    NACA RM L57B21; Cortright and Schroeder, NACA RM E51F26; Compton and Runckel, NASA TM X-1960;
    second-hand). Lengths and diameters in calibres."""
    g = rocket(3.0, 1.0, 5.0, boattail=(length, aft))
    b = body_aero(g, np.array([0.0, 1.0]), 24)
    mach = np.array(list(measured))
    area, _ = boattail(b.profile, len(b.profile.x) - 2, len(b.profile.x) - 1, b.supersonic, mach)
    np.testing.assert_allclose(area / g.ref_area, list(measured.values()), rtol=tolerance)


def shouldered(angle: float, ratio: float = 1.04) -> VehicleGeometry:
    """An ogive and a tube on a wider tube, with a shoulder of the given angle (deg) between them."""
    r, wide = 0.025, 0.025 * ratio
    length = (wide - r) / np.tan(np.radians(angle)) if angle < 90.0 else 0.0
    s = np.linspace(1.0, 0.0, 81)
    shoulder = [BodySegment("shoulder", "transition", np.array([0.3, 0.3 + length]), np.array([wide, r]), 0.0)] if length else []
    return VehicleGeometry([
        BodySegment("rear", "tube", np.array([0.0, 0.3]), np.array([wide, wide]), 0.0), *shoulder,
        BodySegment("front", "tube", np.array([0.3 + length, 0.6]), np.array([r, r]), 0.0),
        BodySegment("nose", "nose", 0.75 - 0.15 * s, r * nose_radius("ogive", s, 3.0), 0.0),
    ], [], [], 2.0 * wide, 0.75, wide)


@pytest.mark.parametrize("mach", [0.5, 1.2, 2.0, 3.0])
def test_a_small_shoulder_costs_little_at_any_angle(mach):
    """One millimetre of extra radius sits in the boundary layer whether it comes as a step or as a
    chamfer, and leaves the nose ahead of it alone. Lift grows by what the wider tube displaces."""
    step = build_aero(shouldered(90.0))
    nose = of(drag_breakdown(step, mach), "nose", "pressure")[0]
    drag = float(static_coefficients(step, mach, 0.0)["ca"])
    slope = stability_breakdown(step, mach)["body"]["cn_alpha"][0]
    for angle in (10.0, 30.0, 45.0, 80.0):
        model = build_aero(shouldered(angle))
        assert of(drag_breakdown(model, mach), "nose", "pressure")[0] == pytest.approx(nose, rel=1e-6), angle
        assert float(static_coefficients(model, mach, 0.0)["ca"]) == pytest.approx(drag, abs=0.012), angle
        assert stability_breakdown(model, mach)["body"]["cn_alpha"][0] == pytest.approx(slope, rel=0.12), angle


def test_boattail_pays_off_and_exhaust_fills_the_base():
    plain, tapered = (build_aero(rocket(0.3, 0.1, 0.8, boattail=b)) for b in (None, (0.1, 0.07)))
    ca = [float(static_coefficients(m, 0.5, 0.0)["ca"]) for m in (plain, tapered)]
    assert ca[1] < ca[0] - 0.05
    base = float(of(drag_breakdown(plain, 0.5), "base", "base")[0])
    area = plain.tables.base_area
    for share in (0.0, 0.4, 1.0, 1.5):
        powered = float(static_coefficients(plain, 0.5, 0.0, exhaust_area=share * area)["ca"])
        assert ca[0] - powered == pytest.approx(min(share, 1.0) * base, rel=1e-6)


# -- fins and small parts ----------------------------------------------------------------------


def test_fin_sections():
    """Below the drag rise only edges that separate cost anything; at Mach 2 a thin double wedge
    has Ackeret's 4 (t/c)^2 / beta on the planform."""
    pressure = {s: of(drag_breakdown(build_aero(model_rocket(section=s)), [0.5, 2.0]), "fins", "pressure")
                for s in ("square", "rounded", "airfoil", "double_wedge")}
    assert pressure["square"][0] > pressure["rounded"][0] > pressure["airfoil"][0] == pressure["double_wedge"][0] == 0.0
    assert pressure["square"][1] > pressure["rounded"][1] > pressure["airfoil"][1] > pressure["double_wedge"][1]
    d, thin = 0.03, 0.0006
    g = basic_finner(d)
    g.fins = [fin_set(4, d, d, d, 0.0, 0.5 * d, thickness=thin, section="double_wedge")]
    wave = of(drag_breakdown(build_aero(g), 2.0), "fins", "pressure")[0] * g.ref_area / (4 * d * d)
    assert wave == pytest.approx(4.0 * (thin / d) ** 2 / np.sqrt(3.0), rel=0.03)


def test_small_parts():
    """An explicit coefficient is used as given; a launch lug that is longer than wide blocks its
    whole disc and a short ring does not."""
    def lug(length, cd=None):
        return DragItem("lug", "launch_lug", 0.1, np.pi * 0.004**2 / 4, cd, length, (0.0145, 0.0), 0.0035, 0.004)

    def added(item):
        g = rocket(0.1, 0.025, 0.3, items=[item])
        return of(drag_breakdown(build_aero(g), 0.02), "lug", "pressure")[0] * g.ref_area / item.frontal_area

    assert added(lug(0.03, cd=0.8)) == pytest.approx(0.8, rel=1e-3)
    assert added(lug(0.03)) > 0.85 > added(lug(0.0005))
    button = DragItem("lug", "rail_button", 0.1, 1e-4, None)
    assert added(button) == pytest.approx(0.8, rel=1e-3)
    unknown = DragItem("lug", "launch_lug", 0.1, 1e-5, None, 0.03)
    with pytest.raises(ValueError, match="outer diameter"):
        added(unknown)


def test_breakdown_adds_up():
    """The parts sum to the axial force that flies, at any speed and with the motor burning."""
    g = model_rocket()
    g.drag_items = [DragItem("lug", "launch_lug", 0.1, np.pi * 0.004**2 / 4, None, 0.03, (0.0145, 0.0), 0.0035, 0.004)]
    model = build_aero(g, AeroOptions(laminar_fraction=0.2))
    mach = np.array([0.03, 0.31, 0.77, 1.02, 1.9])
    for exhaust in (0.0, 2e-4):
        parts = drag_breakdown(model, mach, altitude=1500.0, exhaust_area=exhaust)
        total = sum(sum(v.values()) for v in parts.values())
        np.testing.assert_allclose(total, static_coefficients(model, mach, 0.0, altitude=1500.0, exhaust_area=exhaust)["ca"], rtol=1e-4)


# -- whole vehicles ----------------------------------------------------------------------------


def test_stoney_free_flight_models():
    """Zero-lift drag of three bodies with a long nose, three thin swept fins and a flat base, flown from a helium gun
    (W. E. Stoney, NACA RM L53I01, second-hand). The section of the fins is not known here. Polished as they were, their
    fins may have been laminar too, which would explain most of what the model has too much."""
    d, mach = 1.5 * INCH, np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    flown = {8.91: [0.250, 0.249, 0.338, 0.350, 0.337], 10.63: [0.273, 0.270, 0.336, 0.368, 0.356], 12.13: [0.283, 0.277, 0.345, 0.373, 0.361]}
    chord, span = 1.85 * INCH, 1.75 * INCH
    fins = fin_set(3, chord, chord, span, span, d / 2, thickness=0.05 * INCH, section="rounded", roughness=2e-6)
    error = [static_coefficients(build_aero(rocket(7.13 * d, d, (length - 7.13) * d, [fins], shape="parabolic", parameter=1.0, roughness=2e-6)),
                                 mach, 0.0, reynolds=2.3e7 * mach * d)["ca"] / cd - 1.0 for length, cd in flown.items()]
    assert 0.0 < np.min(error) and np.max(error) < 0.25


def test_hart_free_flight_model():
    """Zero-lift drag of a fineness-11 finned body flown without a sting (R. G. Hart, as cited for
    base drag in the reference files; second-hand). Its boundary layer was partly laminar. On the steep rise at
    Mach 1 his error in Mach number, 0.01, is worth 5 percent. OpenRocket reads 19 to 39 percent high."""
    d = 5.0 * INCH
    fins = fin_set(4, 8.38 * INCH, 1.38 * INCH, 7.0 * INCH, 7.0 * INCH, d / 2, ahead=0.24 * INCH, thickness=0.091 * INCH, section="rounded",
                   roughness=2e-6)
    model = build_aero(rocket(17.5 * INCH, d, 37.56 * INCH, [fins], roughness=2e-6))
    mach, measured = np.array([0.8, 0.9, 1.0, 1.1, 1.2]), np.array([0.333, 0.346, 0.473, 0.487, 0.453])
    reynolds = np.array([20e6, 23e6, 26e6, 29e6, 32e6]) / (55.06 / 5.0)
    ours = static_coefficients(model, mach, 0.0, reynolds=reynolds)["ca"]
    np.testing.assert_allclose(ours, measured, rtol=0.10)
    assert ours[:2] == pytest.approx(measured[:2], rel=0.03)


def test_calisto_against_rasaero():
    """Power-off curve shipped with RocketPy (data/rockets/calisto, MIT), computed with RASAero II.
    That code uses the base drag 0.12 + 0.13 M^2, higher than sting-free tests from Mach 0.7 to 1. Where it put
    the transition is not known; here the layer is turbulent from the tip. At Mach 1.1 and 1.2 it is a fifth
    higher, as OpenRocket is; the flights above side with this model."""
    fins = fin_set(4, 0.12, 0.04, 0.1, 0.08, 0.0635, ahead=0.084, thickness=0.003, roughness=0.0)
    model = build_aero(rocket(0.5583, 0.127, 1.9147, [fins], shape="haack", boattail=(0.06, 0.087), roughness=0.0), AeroOptions(laminar_fraction=0.0))
    curve = {0.1: 0.4019, 0.2: 0.3882, 0.3: 0.3815, 0.5: 0.3812, 0.7: 0.4060, 0.9: 0.4570, 1.0: 0.6274, 1.1: 0.7123, 1.2: 0.6837,
             1.5: 0.5991, 1.8: 0.5390, 2.0: 0.5119}
    mach, theirs = np.array(list(curve.items())).T
    ratio = static_coefficients(model, mach, 0.0)["ca"] / theirs
    assert np.abs(ratio[mach <= 0.5] - 1.0).max() < 0.08 and 0.79 < ratio.min() < ratio.max() < 1.08
