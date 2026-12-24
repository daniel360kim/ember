"""Fin theory against exact solutions of linear lifting-surface and slender-body theory."""

import numpy as np
import pytest
from scipy.special import ellipe
from test_model_shapes import fin_set, model_rocket, rocket

from ember_sim.aero.fins import fin_aero, mean_chord, outline_area, stall_angle
from ember_sim.aero.interference import cross_flow_factors, finite_span
from ember_sim.aero.lifting_surface import carry_over, subsonic, supersonic
from ember_sim.aero.build import MACH, build_aero
from ember_sim.aero import static_coefficients


def trapezoid(root, tip, span, sweep):
    return np.array([[0.0, 0.0], [root, 0.0], [sweep + tip, span], [sweep, span]])


def slope(load, outline):
    """Lift-curve slope on the panel's own area."""
    return load.area / outline_area(outline)[0]


def test_circular_wing():
    """Jordan's exact solution (AIAA Journal 11, 1973) is 1.7900 per radian (value from memory)."""
    t = np.linspace(0.0, np.pi, 81)
    disc = np.stack([1.0 - np.cos(t), np.sin(t)], axis=1)
    assert slope(subsonic(disc, 0.0, 0.0), disc) == pytest.approx(1.7900, rel=2e-3)


@pytest.mark.parametrize("mach", [0.0, 0.8])
def test_slender_wing_does_not_know_the_mach_number(mach):
    """R. T. Jones: slope pi A / 2, loaded at the leading edge of a rectangle and two thirds
    down a delta, at any Mach number (NACA Report 835, 1946)."""
    aspect = 0.05
    plank, delta = trapezoid(1.0, 1.0, aspect / 2, 0.0), trapezoid(1.0, 1e-6, aspect / 4, 1.0)
    assert slope(subsonic(plank, mach, 0.0), plank) == pytest.approx(np.pi * aspect / 2, rel=5e-3)
    load = subsonic(delta, mach, 0.0, chordwise=20)                    # a needle needs a finer net
    assert slope(load, delta) == pytest.approx(np.pi * aspect / 2, rel=0.02)
    assert load.x == pytest.approx(2.0 / 3.0, abs=0.01)


@pytest.mark.parametrize("mach", [1.07, 1.45])
def test_long_low_strakes_stay_slender(mach):
    """Their net must not grow out of hand either: refined like that of an ordinary fin, this one
    would take gigabytes."""
    strake = trapezoid(1.0, 0.9, 0.02, 0.1)
    aspect = 2.0 * 0.02 / 0.95
    assert slope(supersonic(strake, mach, 0.0), strake) == pytest.approx(np.pi * aspect / 2, rel=0.03)


def test_subsonic_compressibility_is_goetherts_rule():
    """The slope of a wing at Mach M is that of a wing stretched by 1 / beta, over beta."""
    beta = 0.6
    fin, stretched = trapezoid(1.0, 0.5, 0.8, 0.4), trapezoid(1.0 / beta, 0.5 / beta, 0.8, 0.4 / beta)
    assert slope(subsonic(fin, 0.8, 0.0), fin) == pytest.approx(slope(subsonic(stretched, 0.0, 0.0), stretched) / beta, rel=1e-9)


@pytest.mark.parametrize("mach, span", [(1.2, 1.0), (1.5, 0.75), (2.0, 0.5), (3.0, 0.5)])
def test_supersonic_rectangle(mach, span):
    """Exact linear theory: 4/beta (1 - 1/(2 beta A)), centre of pressure
    (beta A - 2/3) / (2 beta A - 1) of the chord."""
    fin = trapezoid(1.0, 1.0, span, 0.0)
    load = supersonic(fin, mach, 0.0)
    beta = np.sqrt(mach**2 - 1.0)
    r = beta * 2.0 * span
    assert slope(load, fin) == pytest.approx(4.0 / beta * (1.0 - 1.0 / (2.0 * r)), rel=5e-3)
    assert load.x == pytest.approx((r - 2.0 / 3.0) / (2.0 * r - 1.0), abs=3e-3)


@pytest.mark.parametrize("mach, span", [(1.3, 0.5), (1.5, 0.5), (2.0, 0.8), (3.0, 0.5)])
def test_supersonic_delta(mach, span):
    """4 / beta with supersonic leading edges, Stewart's 2 pi tan(eps) / E(k) with subsonic ones."""
    fin = trapezoid(1.0, 1e-6, span, 1.0)
    m = span * np.sqrt(mach**2 - 1.0)
    exact = 4.0 / np.sqrt(mach**2 - 1.0) if m >= 1.0 else 2.0 * np.pi * span / ellipe(1.0 - m * m)
    load = supersonic(fin, mach, 0.0)
    assert slope(load, fin) == pytest.approx(exact, rel=0.015)
    assert load.x == pytest.approx(2.0 / 3.0, abs=0.01)


@pytest.mark.parametrize("mach", [1.2, 1.4, 2.5])
@pytest.mark.parametrize("end", [0.6, 1.0, 20.0])
def test_supersonic_carry_over(mach, end):
    """One rectangular fin beside a flat body: the pressure 4 / (pi beta) arccos(beta y / x) of its
    root, integrated between the Mach lines from the root's edges (NACA Report 1307). With the
    body ending at the trailing edge that region is a triangle and the centre lies at 2/3."""
    beta, width = np.sqrt(mach**2 - 1.0), 1.0
    y = (np.arange(1000)[:, None] + 0.5) * width / 1000
    x = beta * y + (np.arange(1000) + 0.5) / 1000                      # one chord behind the Mach line
    pressure = np.where(x < end, np.arccos(beta * y / x), 0.0)
    lift, centre = carry_over(trapezoid(1.0, 1.0, 1.0, 0.0), mach, 0.5 * width, end)
    assert lift == pytest.approx(4.0 / (np.pi * beta) * pressure.mean() * width, rel=5e-3)
    assert centre == pytest.approx((pressure * x).sum() / pressure.sum(), rel=5e-3)


@pytest.mark.parametrize("tau", [0.2, 1.0 / 3.0, 0.5])
def test_two_fins_reproduce_the_closed_forms(tau):
    """NACA Report 1307, eqs. 14 and 19, and their sum rule K_W + K_B = (1 + tau)^2."""
    g = 1.0 / tau - tau
    on_wing = 2.0 / (np.pi * (1 - tau) ** 2) * ((1 + tau**4) * (0.5 * np.arctan(g / 2) + np.pi / 4) - tau**2 * (g + 2 * np.arctan(tau)))
    q = 1.0 / tau
    arc = np.arcsin((q * q - 1) / (q * q + 1))
    deflected = (np.pi**2 / 4 * (q + 1) ** 2 / q**2 + np.pi * (q * q + 1) ** 2 / (q * (q - 1)) ** 2 * arc - 2 * np.pi * (q + 1) / (q * (q - 1))
                 + (q * q + 1) ** 2 / (q * (q - 1)) ** 2 * arc**2 - 4 * (q + 1) / (q * (q - 1)) * arc
                 + 8 / (q - 1) ** 2 * np.log((q * q + 1) / (2 * q))) / np.pi**2
    f = cross_flow_factors(2, tau)
    assert f.upwash == pytest.approx(on_wing, rel=2e-3)
    assert f.upwash + f.body == pytest.approx((1 + tau) ** 2, rel=2e-3)
    assert f.deflection == pytest.approx(deflected, rel=2e-3)


def test_many_fins_shade_each_other():
    """Three or four fins work like independent pairs; six and eight at aspect ratio 2 keep the
    0.913 and 0.810 of MIL-HDBK-762 p. 5-24 (second-hand)."""
    four = cross_flow_factors(4, 1.0 / 3.0).upwash
    relative = {n: float(finite_span(cross_flow_factors(n, 1.0 / 3.0).upwash / four, 2.0)) for n in (3, 6, 8)}
    assert relative[3] == pytest.approx(1.0, abs=0.03)
    assert relative[6] == pytest.approx(0.913, abs=0.01)
    assert relative[8] == pytest.approx(0.810, abs=0.01)


def test_tables_pass_through_mach_one_without_a_spike():
    """The finite span, not 1 / beta, limits the lift near Mach 1. The centre of pressure moves
    from about a quarter of the mean chord, a little ahead of it at this aspect ratio, to half."""
    f = model_rocket().fins[0]
    t = fin_aero(f, MACH, 1.0)
    assert np.all(np.isfinite(t.slope)) and t.slope.max() < 1.45 * t.slope[0]
    assert np.abs(np.diff(t.slope)).max() < 0.08 * t.slope[0]          # per 0.025 in Mach number
    chord, _ = mean_chord(f.outline)
    _, centroid = outline_area(f.outline)
    behind = (f.z_root_le - t.z_ac - centroid[0]) / chord + 0.5  # share of the mean chord
    assert behind[0] == pytest.approx(0.25, abs=0.06)
    assert behind[-1] == pytest.approx(0.5, abs=0.03)
    assert np.all(np.diff(behind) > -2e-3), "it never jumps forward on the way"


def test_outline_is_all_that_matters():
    """Extra points on the edges change nothing, and an ellipse carries the lift of an ellipse."""
    base = trapezoid(0.05, 0.03, 0.03, 0.025)
    dense = np.concatenate([np.linspace(a, b, 7)[:-1] for a, b in zip(base, np.roll(base, -1, axis=0))])
    plain, detailed = (fin_aero(fin_set(3, 0.05, 0.03, 0.03, 0.025, 0.0125, outline=o), MACH, 0.05) for o in (base, dense))
    np.testing.assert_allclose(detailed.slope, plain.slope, rtol=1e-3)
    np.testing.assert_allclose(detailed.z_ac, plain.z_ac, atol=1e-5)
    t = np.linspace(0.0, np.pi, 41)
    half_disc = np.stack([0.05 * (1.0 - np.cos(t)), 0.05 * np.sin(t)], axis=1)
    round_fin = fin_aero(fin_set(3, 0.1, 0.0, 0.05, 0.05, 0.0125, outline=half_disc), MACH, 0.1)
    assert round_fin.slope[0] / outline_area(half_disc)[0] == pytest.approx(1.790, rel=0.01)


def test_stall_angle_follows_the_measured_peaks():
    """Lift of thin wings peaks near 40, 23, 20 and 18 deg at aspect ratios 1, 1.5, 2 and 3 (second-hand)."""
    np.testing.assert_allclose(np.degrees([stall_angle(a) for a in (1.0, 1.5, 2.0, 3.0)]), [40.0, 23.0, 20.0, 18.0], atol=4.0)


@pytest.mark.parametrize("aspect, taper, section, measured", [
    (1.0, 1.0, "square", (1.25, 1.39, 1.54, 1.59)),              # beveled plate, NASA TR R-428
    (1.5, 1.0, "square", (1.42, 1.42, 1.41, 0.99)),              # flat plates, NACA TM 798
    (2.0, 1.0, "square", (1.30, 1.22, 1.02, 0.76)),
    (1.33, 0.5, "double_wedge", (1.46, 1.58, 1.59, 1.40)),       # sharp clipped delta, NASA TM-2001-210652
    (2.0, 0.5, "airfoil", (1.05, 1.17, 1.14, 0.97)),             # NACA 64A010 and 0005, NASA Memo 2-27-59A
    (3.0, 0.5, "airfoil", (1.01, 0.98, 0.76, 0.54)),
    (2.0, 1e-3, "airfoil", (1.03, 0.96, 1.11, 1.14)),
])
def test_wings_at_10_to_25_degrees(aspect, taper, section, measured):
    """Normal force of a pair of fins without a body over its slope times the incidence, within 0.2 root mean square
    (second-hand). Sharp wings of low aspect ratio gain half as much again before they stall, round-nosed ones little."""
    root = 4.0 / aspect / (1.0 + taper)
    pair = fin_set(2, root, taper * root, 1.0, (1.0 - taper) * root, 0.01, thickness=0.03 * root, section=section)
    alpha = np.radians([0.2, 10.0, 15.0, 20.0, 25.0])
    with_fins, bare = (static_coefficients(build_aero(rocket(0.05, 0.02, 6.0, fins)), 0.2, alpha, phi=0.5 * np.pi)["cn"] for fins in ([pair], []))
    normal = with_fins - bare
    assert np.sqrt(np.mean((normal[1:] / alpha[1:] / (normal[0] / alpha[0]) - measured) ** 2)) < 0.2


def test_fin_across_the_wind_is_a_flat_plate():
    """Broadside a fin has the 1.17 of Hoerner's plates, and twice its own area counts for two fins."""
    finned, bare = model_rocket(count=2), model_rocket(count=2)
    bare.fins = []
    across = [float(static_coefficients(build_aero(g), 0.01, np.pi / 2, phi=np.pi / 2)["cn"]) for g in (finned, bare)]
    area = outline_area(finned.fins[0].outline)[0]
    assert (across[0] - across[1]) * finned.ref_area / (2.0 * area) == pytest.approx(1.17, rel=0.01)


def test_fins_without_span_are_refused():
    flat = fin_set(3, 0.05, 0.03, 0.0, 0.0, 0.0125)
    with pytest.raises(ValueError, match="no span"):
        fin_aero(flat, MACH, 0.05)
