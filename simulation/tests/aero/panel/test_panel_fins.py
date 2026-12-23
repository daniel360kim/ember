"""Fins alone against lifting-surface results, and fins on bodies against slender-body theory.

The slender-body results are derived here from the cross-flow plane, not copied: see
``slender_lift`` and ``slender_roll``.
"""

import numpy as np
import pytest
from panel_shapes import fin_set, polygon_area, rocket, wing
from scipy.integrate import quad

from ember_sim.aero.panel import PanelSystem


def lift_slope(outline, span: float, root: float, mach: float = 0.0, panels: int = 200) -> float:
    """Slope on the area of both fins, for flow across the plane of the wing."""
    alpha = np.radians(0.5)
    return PanelSystem(wing(outline, span, root), mach, panels).solve(alpha, np.pi / 2).cn / alpha / (2 * polygon_area(outline))


def diederich(aspect: float, sweep_mid: float) -> float:
    """Diederich's correlation (NACA TN 2335), the one inside Barrowman's equations."""
    return 2 * np.pi * aspect / (2 + np.sqrt(4 + (aspect / np.cos(sweep_mid)) ** 2))


def rectangle(aspect: float):
    return [[0, 0], [0, aspect / 2], [1, aspect / 2], [1, 0]]


def delta(aspect: float):
    return [[0, 0], [2 / aspect, 0.5], [2 / aspect, 0]]


def test_circular_wing():
    """The one planform with a closed-form lift: 32 / (8 + pi^2) (quoted by Tuck, J. Austral. Math. Soc. B 35, 1993)."""
    t = np.linspace(-np.pi / 2, np.pi / 2, 181)
    half_disc = np.stack([1 + np.sin(t), np.cos(t)], axis=1)
    assert lift_slope(half_disc, 1.0, 2.0) == pytest.approx(32 / (8 + np.pi**2), rel=0.005)


@pytest.mark.parametrize("aspect", [1.0, 2.0, 4.0])
def test_rectangular_wing(aspect):
    """Helmbold's formula (Diederich without sweep) runs 2 to 8 percent above lifting-surface theory here."""
    ratio = lift_slope(rectangle(aspect), aspect / 2, 1.0) / diederich(aspect, 0.0)
    assert 0.92 < ratio < 0.99


def test_delta_wings():
    """Between Diederich's correlation and Jones's slender limit pi A / 2, and tending to the latter."""
    assert lift_slope(delta(1.0), 0.5, 2.0) == pytest.approx(diederich(1.0, np.arctan(2.0)), rel=0.04)
    slender = [lift_slope(delta(a), 0.5, 2 / a) / (np.pi * a / 2) for a in (0.5, 0.25, 0.125)]
    assert slender[0] < slender[1] < slender[2] < 1.0
    assert slender[2] == pytest.approx(1.0, abs=0.04)


def test_swept_wing():
    aspect, sweep = 5.0, np.radians(45)
    outline = [[0, 0], [aspect / 2, aspect / 2], [aspect / 2 + 1, aspect / 2], [1, 0]]
    assert lift_slope(outline, aspect / 2, 1.0) == pytest.approx(diederich(aspect, sweep), rel=0.07)


def test_prandtl_glauert_similarity():
    """A wing at Mach M is the wing of aspect ratio beta A in incompressible flow, over beta."""
    assert lift_slope(rectangle(2.0), 1.0, 1.0, mach=0.6) == pytest.approx(lift_slope(rectangle(1.6), 0.8, 1.0) / 0.8, rel=1e-4)


# --- fins on a body ---------------------------------------------------------------


def slender_lift(n: int, a: float) -> float:
    """Lift area per radian that n >= 3 thin fins of tip radius 1 add to a body of radius ``a``.

    ``z^(n/2) + a^n / z^(n/2) = w^(n/2) + c^n / w^(n/2)`` maps the section to a circle of radius c.
    The section's apparent mass is then rho (2 pi c^2 - pi a^2), the body's own is rho pi a^2, and
    lift is U^2 alpha times the apparent mass at the trailing edge.
    """
    c = (0.5 * (1 + a**n)) ** (2 / n)
    return 4 * np.pi * (c**2 - a**2)


def slender_roll(n: int, a: float, m: int = 1 << 14) -> float:
    """Rolling moment per dynamic pressure and radian of cant, for fins of tip radius 1.

    By reciprocity with the same section spinning at unit rate, whose stream function on the
    surface is r^2 / 2: ``M = 2 q delta integral(jump of phi_spin) dr``. phi_spin is the harmonic
    conjugate of r^2 / 2 on the circle of the mapping above. For n = 2 and no body this gives 4/3.
    """
    c = (0.5 * (1 + a**n)) ** (2 / n)
    t = (np.arange(m) + 0.5) * 2 * np.pi / m
    x = np.maximum(2 * c ** (n / 2) * np.abs(np.cos(n * t / 2)), 2 * a ** (n / 2))
    r = (0.5 * (x + np.sqrt(np.maximum(x**2 - 4 * a**n, 0)))) ** (2 / n)
    phi = np.real(np.fft.ifft(-1j * np.sign(np.fft.fftfreq(m)) * np.fft.fft(0.5 * r**2)))
    return 2 * abs((phi * np.gradient(r, t)).sum()) * 2 * np.pi / m


def slender_interference(a: float) -> tuple[float, float]:
    """K_T(B) and K_B(T) of two fins, tip radius 1, on a body of radius ``a`` (as in NACA Report 1307).

    The potential on the fin is ``alpha U sqrt((1 + a^2)^2 - (y + a^2 / y)^2)``; the total is
    (1 + a)^2 times the lift of the fins joined without the body.
    """
    on_fins = quad(lambda y: np.sqrt(max((1 + a * a) ** 2 - (y + a * a / y) ** 2, 0.0)), a, 1.0)[0]
    fins = on_fins / (np.pi * (1 - a) ** 2 / 4)
    return fins, (1 + a) ** 2 - fins


def mounted(count: int, a: float, chord: float, cant: float = 0.0):
    """Delta fins of tip radius 1 m halfway along a long body of radius ``a``."""
    fins = fin_set(count, chord, 1e-6, 1 - a, chord, a, z_le=6 + chord, cant=cant)
    return rocket(a, 6 * a, 12 + chord, [fins]), fins


def isolated_lift(fins) -> float:
    """Lift area per radian of two of the fins joined without the body; 2 pi span^2 in the slender limit."""
    return lift_slope(fins.outline, fins.span, fins.root_chord, panels=160) * 2 * polygon_area(fins.outline)


@pytest.mark.parametrize("a", [0.2, 0.5])
def test_interference_factors(a):
    """Shares of the added lift on fins and body, over the lift of the isolated fins so that their
    finite aspect ratio drops out."""
    alpha, chord = np.radians(0.5), 6 * (1 - a)
    g, fins = mounted(2, a, chord)
    f = PanelSystem(g, 0.0, 1400).solve(alpha, np.pi / 2)
    body = PanelSystem(rocket(a, 6 * a, 12 + chord), 0.0, 700).solve(alpha, np.pi / 2)
    unit = isolated_lift(fins) * alpha / g.ref_area
    expected = slender_interference(a)
    assert f.info["cn_fins"] / unit == pytest.approx(expected[0], rel=0.015)
    assert (f.info["cn_body"] - body.cn) / unit == pytest.approx(expected[1], rel=0.03)


@pytest.mark.parametrize("count", [3, 4])
def test_multiple_fins_approach_slender_body_theory(count):
    """Added lift and roll forcing of three and four fins, mutual interference included."""
    a, angle = 0.4, np.radians(0.5)
    g, fins = mounted(count, a, chord=12.0, cant=angle)
    s = PanelSystem(g, 0.0, 1400)
    lift = (s.solve(angle).cn - 2 * angle) * g.ref_area / angle
    roll = s.solve(0.0).cl * g.ref_area * g.ref_diameter / angle
    not_quite_slender = isolated_lift(fins) / (2 * np.pi * fins.span**2)
    assert lift == pytest.approx(not_quite_slender * slender_lift(count, a), rel=0.025)
    assert roll == pytest.approx(slender_roll(count, a), rel=0.05)


def test_slender_formulas_reduce_to_known_cases():
    """Cruciform fins without a body carry pi s^2 / 2 * 4, and a flat differential wing 4/3 s^3."""
    assert slender_lift(4, 1e-9) == pytest.approx(2 * np.pi)
    assert slender_roll(2, 1e-9) == pytest.approx(4 / 3, rel=1e-4)
    fins, body = slender_interference(0.5)
    assert slender_lift(4, 0.5) == pytest.approx((fins + body) * 2 * np.pi * 0.25)
