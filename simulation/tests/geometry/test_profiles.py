"""Nose cone and transition profiles against closed forms and other programs."""

import numpy as np
import pytest

from ember_sim.geometry.massprops import revolved
from ember_sim.geometry.shapes import nose_profile, resample, transition_profile
from ember_sim.spec.vehicle import NoseCone, Transition

L, R = 0.25, 0.04
FAMILIES = [
    ("conical", None), ("ogive", 1.0), ("ogive", 0.5), ("elliptical", None), ("power", 0.5), ("power", 0.75), ("parabolic", 1.0), ("parabolic", 0.5),
    ("haack", 0.0), ("haack", 1 / 3),
]


def volume(x, r):
    return revolved("", 1.0, x, r).mass


def tangent_ogive_volume(length, radius):
    """pi int r^2 dx for a circular arc, integrated by hand."""
    rho = (radius**2 + length**2) / (2 * radius)
    return np.pi * (length * rho**2 - length**3 / 3 - (rho - radius) * rho**2 * np.arcsin(length / rho))


@pytest.mark.parametrize("shape, param, fill", [
    ("conical", None, 1 / 3),
    ("elliptical", None, 2 / 3),
    ("power", 0.5, 1 / 2),
    ("power", 0.75, 1 / 2.5),
    ("power", 0.2, 1 / 1.4),
    ("parabolic", 1.0, 8 / 15),
    ("parabolic", 0.0, 1 / 3),
    ("haack", 0.0, 1 / 2),               # int of the Haack area law: 1/2 + 3 C / 16
    ("haack", 1 / 3, 1 / 2 + 1 / 16),
    ("haack", 2 / 3, 1 / 2 + 1 / 8),
    ("ogive", 1.0, tangent_ogive_volume(L, R) / (np.pi * R**2 * L)),
    ("ogive", 0.0, 1 / 3),
])
def test_volume_as_a_fraction_of_the_cylinder(shape, param, fill):
    x, r = nose_profile(shape, param, L, R)
    assert (x[0], r[0], x[-1]) == (0.0, 0.0, pytest.approx(L)) and r[-1] == pytest.approx(R)
    assert volume(x, r) / (np.pi * R**2 * L) == pytest.approx(fill, rel=3e-7)


def test_secant_ogive_is_the_front_of_a_longer_tangent_ogive():
    x, r = nose_profile("ogive", 0.6, L, R)
    x_c = L / 0.6                                            # length of the whole tangent ogive
    y0 = (2 * x_c * L - L**2 - R**2) / (2 * R)               # from the arc passing through (0, 0) and (L, R)
    whole = nose_profile("ogive", 1.0, x_c, np.hypot(x_c, y0) - y0)
    np.testing.assert_allclose(r, np.interp(x, *whole), atol=1e-8)


def test_ogive_shorter_than_its_radius_continues_as_an_ellipsoid():
    """A tangent ogive becomes a hemisphere at L = R and has no arc below that."""
    for length in (0.6 * R, 0.999 * R):
        np.testing.assert_allclose(nose_profile("ogive", 1.0, length, R)[1], nose_profile("elliptical", None, length, R)[1], atol=1e-6)
    np.testing.assert_allclose(nose_profile("ogive", 1.0, 1.0001 * R, R)[1], nose_profile("ogive", 1.0, 0.9999 * R, R)[1], atol=2e-5)


@pytest.mark.parametrize("shape, param", FAMILIES)
@pytest.mark.parametrize("tip", [0.002, 0.01, 0.03])
def test_blunted_nose_keeps_its_length_and_ends_in_a_tangent_sphere(shape, param, tip):
    x, r = nose_profile(shape, param, L, R, tip)
    assert x[-1] == pytest.approx(L, abs=1e-12) and r[-1] == pytest.approx(R)
    angle = np.arctan2(np.diff(r), np.diff(x))
    assert np.abs(np.diff(angle)).max() < 0.006, "a kink where sphere and curve meet"
    assert np.diff(angle).max() < 1e-6, "the contour must stay convex"
    on_sphere = np.hypot(x - tip, r) / tip
    if volume(x, r) != pytest.approx(volume(*nose_profile(shape, param, L, R)), rel=1e-9):
        assert on_sphere[10] == pytest.approx(1.0, abs=1e-9)
    else:  # already blunter than the sphere
        assert shape in ("elliptical", "power") and on_sphere[10] > 1.0


def test_blunted_cone_matches_the_textbook_contact_point():
    """For the pointed cone underneath, x_t = L^2 / R sqrt(r_n^2 / (R^2 + L^2))."""
    tip = 0.01
    x, r = nose_profile("conical", None, L, R, tip)
    slope = (r[-1] - r[-2]) / (x[-1] - x[-2])
    pointed = R / slope
    contact = pointed**2 / R * np.sqrt(tip**2 / (R**2 + pointed**2))
    start = pointed - L                                      # tip of the finished part, from the virtual tip
    assert start == pytest.approx(contact + np.sqrt(tip**2 - (contact * slope) ** 2) - tip, abs=1e-9)
    assert np.interp(contact - start, x, r) == pytest.approx(contact * slope, abs=1e-8)


def test_tip_radius_has_to_be_smaller_than_the_base():
    with pytest.raises(ValueError, match="tip radius 50 mm must be smaller"):
        nose_profile("conical", None, L, R, 0.05)


@pytest.mark.parametrize("shape, param", FAMILIES)
def test_transition_joins_both_ends_and_is_symmetric(shape, param):
    x, r = transition_profile(shape, param, 0.06, 0.0635, 0.0435)
    assert (x[0], r[0], r[-1]) == (0.0, 0.0635, 0.0435) and x[-1] == pytest.approx(0.06)
    assert np.all(np.diff(r) <= 0) and np.all(np.diff(x) > 0)
    flare = transition_profile(shape, param, 0.06, 0.0435, 0.0635)
    np.testing.assert_allclose(flare[0], 0.06 - x[::-1], atol=1e-15)
    np.testing.assert_allclose(flare[1], r[::-1], atol=1e-15)


def test_tangent_ogive_boat_tail_leaves_the_tube_smoothly():
    x, r = transition_profile("ogive", None, 0.06, 0.0635, 0.0435)
    assert abs((r[1] - r[0]) / (x[1] - x[0])) < 1e-3
    assert transition_profile("ogive", None, 0.06, 0.05, 0.05)[1].tolist() == [0.05, 0.05]


def test_resampling_keeps_ends_and_volume():
    for shape, param in FAMILIES:
        x, r = nose_profile(shape, param, L, R, 0.003)
        xs, rs = resample(x, r, 121)
        assert len(xs) == 121 and (xs[0], rs[0], xs[-1], rs[-1]) == (x[0], r[0], x[-1], r[-1])
        assert volume(xs, rs) == pytest.approx(volume(x, r), rel=6e-5)


def test_shapes_agree_with_rocketpy():
    rocketpy = pytest.importorskip("rocketpy")
    kinds = {"conical": ("conical", None), "ogive": ("ogive", 1.0), "elliptical": ("elliptical", None), "parabolic": ("parabolic", 1.0),
             "lvhaack": ("haack", 1 / 3), "vonkarman": ("haack", 0.0), "powerseries": ("power", 0.6)}
    for kind, (shape, param) in kinds.items():
        theirs = rocketpy.NoseCone(length=L, kind=kind, base_radius=R, rocket_radius=R, power=0.6 if kind == "powerseries" else None)
        x, r = nose_profile(shape, param, L, R)
        at = np.array([0.03, 0.1, 0.4, 0.8, 0.97]) * L
        np.testing.assert_allclose(np.interp(at, x, r), [theirs.y_nosecone.get_value_opt(a) for a in at], atol=1e-8)


def test_a_power_series_may_not_end_in_a_flat_face():
    """Below an exponent of 0.1 the lift at the rim of such a nose is wrong, at zero even its sign. Zero is an ordinary value for a Haack nose."""
    nose, tail = dict(length=L, diameter=2 * R), dict(length=L, fore_diameter=2 * R, aft_diameter=R)
    for component, size in ((NoseCone, nose), (Transition, tail)):
        assert component(shape="power", shape_param=0.1, **size).shape_param == 0.1
        assert component(shape="haack", shape_param=0.0, **size).shape_param == 0.0
        with pytest.raises(ValueError, match="at least 0.1"):
            component(shape="power", shape_param=0.05, **size)
