"""Burn-back of every grain geometry against closed forms and an independent geometry kernel."""

import math

import numpy as np
import pytest

from ember_sim.propulsion.grains import BurningGrain
from ember_sim.spec.vehicle import Grain

WALL = 0.0375


def grain(geometry, core=0.02, ends=2, length=0.1, **params):
    return Grain(geometry=geometry, outer_diameter=2 * WALL, core_diameter=core, length=length, inhibited_ends=ends, params=params)


PORTS = {
    "bates": grain("bates", 0.03),
    "star": grain("star", points=5, point_diameter=0.05),
    "finocyl": grain("finocyl", fins=4, fin_width=0.004, fin_length=0.015),
    "moonburner": grain("moonburner", core_offset=0.02),
    "c_slot": grain("c_slot", 0.0, slot_width=0.01, slot_depth=0.045),
    "keyhole": grain("c_slot", 0.02, slot_width=0.006, slot_depth=0.03),
}


def outline(name):
    """The same port built from primitives by shapely."""
    shapely = pytest.importorskip("shapely")
    from shapely import affinity
    from shapely.geometry import Point, Polygon, box

    disc = lambda r, x=0.0: Point(x, 0).buffer(r, quad_segs=90)  # noqa: E731
    if name == "star":
        corners = [(r * math.cos(math.pi * k / 5), r * math.sin(math.pi * k / 5)) for k, r in enumerate([0.025, 0.01] * 5)]
        return shapely, Polygon(corners)
    if name == "finocyl":
        fins = [affinity.rotate(box(0, -0.002, 0.025, 0.002), 90 * k, origin=(0, 0)) for k in range(4)]
        return shapely, shapely.union_all([disc(0.01), *fins])
    slots = {"c_slot": box(WALL - 0.045, -0.005, 1, 0.005), "keyhole": box(WALL - 0.03, -0.003, 1, 0.003).union(disc(0.01))}
    return shapely, {"bates": disc(0.015), "moonburner": disc(0.01, 0.02), **slots}[name]


@pytest.mark.parametrize("name", PORTS)
def test_remaining_area_matches_exact_distances_on_a_lattice(name):
    """Count lattice points that lie deeper than x, measuring depth with shapely."""
    shapely, port = outline(name)
    n = 500
    g = ((np.arange(n) + 0.5) / n * 2 - 1) * WALL * math.sqrt(2)
    u, v = np.meshgrid(g, g)
    x, y = u * math.cos(0.3) - v * math.sin(0.3), u * math.sin(0.3) + v * math.cos(0.3)  # not aligned with any slot
    inside = np.hypot(x, y) < WALL
    depth = shapely.distance(port, shapely.points(x[inside], y[inside]))
    section, disc_area = BurningGrain(PORTS[name]).section, math.pi * WALL**2
    cell = 2 * math.sqrt(2) * WALL / n
    assert section.web - 1.5 * cell < depth.max() < section.web + 1e-6
    for fraction in (0.0, 0.1, 0.3, 0.6, 0.9):
        counted = np.mean(depth > fraction * section.web) * disc_area
        assert section.area(fraction * section.web) == pytest.approx(counted, abs=1e-3 * disc_area)


def test_initial_perimeters():
    def perimeter(name):
        return float(BurningGrain(PORTS[name]).section.perimeter(0.0))

    edge = math.sqrt(0.025**2 + 0.01**2 - 2 * 0.025 * 0.01 * math.cos(math.pi / 5))
    assert perimeter("star") == pytest.approx(10 * edge, rel=2e-3)
    meets = math.asin(0.002 / 0.01)  # half angle at which a fin leaves the core
    sides = 0.025 - 0.01 * math.cos(meets)
    assert perimeter("finocyl") == pytest.approx(2 * math.pi * 0.01 - 8 * meets * 0.01 + 4 * (2 * sides + 0.004), rel=2e-3)
    chord = WALL - math.sqrt(WALL**2 - 0.005**2)  # the slot's sides end on the round wall
    assert perimeter("c_slot") == pytest.approx(2 * (0.045 - chord) + 0.01, rel=2e-3)
    assert perimeter("moonburner") == pytest.approx(2 * math.pi * 0.01, rel=1e-4)


def test_star_burns_back_like_an_offset_polygon():
    """Moving every edge out by x adds an arc at each tip and trims both edges at each valley.

    With half-angle ``a`` at the tips the angles of a 10-gon leave a turn of ``pi/2 - pi/5 - a``
    per edge at the valleys, so P(x) = 10 (edge + x (pi/2 - a) - x tan(pi/2 - pi/5 - a)).
    """
    section, x = BurningGrain(PORTS["star"]).section, 0.002
    edge = np.array([0.025 - 0.01 * math.cos(math.pi / 5), 0.01 * math.sin(math.pi / 5)])
    a = math.atan2(edge[1], edge[0])
    expected = 10 * (np.hypot(*edge) + x * (math.pi / 2 - a) - x * math.tan(math.pi / 2 - math.pi / 5 - a))
    assert float(section.perimeter(x)) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("inhibited", [0, 1, 2])
def test_bates_closed_form(inhibited):
    g = BurningGrain(grain("bates", 0.03, ends=inhibited))
    x = np.linspace(0, 0.99 * (WALL - 0.015), 50)
    port, length = 0.015 + x, 0.1 - (2 - inhibited) * x
    np.testing.assert_allclose(g.volume(x), math.pi * (WALL**2 - port**2) * length, rtol=1e-5)
    np.testing.assert_allclose(g.burning_area(x), 2 * math.pi * port * length + (2 - inhibited) * math.pi * (WALL**2 - port**2), rtol=2e-5)
    polar = 0.5 * math.pi * (WALL**4 - port**4)
    np.testing.assert_allclose(g.section.polar_moment(x), polar, atol=2e-5 * polar[0], rtol=0)
    np.testing.assert_allclose(g.centre_shift(x), 0.5 * x if inhibited == 1 else 0.0)


def test_rod_and_tube_is_neutral():
    """The rod loses exactly the perimeter that the tube gains."""
    g = BurningGrain(grain("rod_tube", 0.045, ends=2, rod_diameter=0.03))
    x = np.linspace(0, 0.0149, 40)
    np.testing.assert_allclose(g.section.perimeter(x), 2 * math.pi * (0.015 + 0.0225), rtol=1e-3)
    assert g.burnout_depth == pytest.approx(0.015, rel=1e-6)


@pytest.mark.parametrize("name", PORTS)
def test_burning_area_integrates_to_the_volume(name):
    spec = PORTS[name].model_copy(update={"inhibited_ends": 0})
    g = BurningGrain(spec)
    x = np.linspace(0, g.burnout_depth, 4001)
    assert np.trapezoid(g.burning_area(x), x) == pytest.approx(float(g.volume(0.0)), rel=1e-3)
    assert float(g.volume(g.burnout_depth)) == pytest.approx(0.0, abs=1e-12)


def test_short_grain_burns_out_through_its_ends():
    g = BurningGrain(grain("bates", 0.03, ends=0, length=0.02))
    assert g.burnout_depth == pytest.approx(0.01)
    assert float(g.burning_area(0.0101)) == 0.0


@pytest.mark.parametrize("spec, message", [
    (dict(geometry="star", core=0.02), "missing point_diameter, points"),
    (dict(geometry="bates", core=0.02, points=5), "unknown entries points; it takes none"),
    (dict(geometry="star", core=0.02, points=5.5, point_diameter=0.05), "points must be a whole number"),
    (dict(geometry="star", core=0.05, points=5, point_diameter=0.04), "between core_diameter and outer_diameter"),
    (dict(geometry="finocyl", core=0.02, fins=4, fin_width=0.004, fin_length=0.03), "reduce fin_length"),
    (dict(geometry="moonburner", core=0.03, core_offset=0.03), "cuts through the outer surface"),
    (dict(geometry="rod_tube", core=0.02, rod_diameter=0.03), "rod_diameter must be smaller"),
    (dict(geometry="bates", core=0.0), "use 'endburner'"),
    (dict(geometry="bates", core=0.08), "smaller than outer_diameter"),
    (dict(geometry="endburner", core=0.01), "an end burner has no port"),
])
def test_impossible_grains_are_explained(spec, message):
    with pytest.raises(ValueError, match=message):
        BurningGrain(grain(**spec))
