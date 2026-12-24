"""Axis, outline and pieces of the body, from bare triangles made with textbook equations."""

import numpy as np
import pytest
import trimesh

import plain_meshes as pm
from ember_sim.cad.axis import Frame, find_axis, frame_along
from ember_sim.cad.outline import measure_outline, nose_evidence
from ember_sim.cad.profile import find_pieces

L, R = 200.0, 30.0
RHO = (R**2 + L**2) / (2 * R)


def arc_through_tip_and_base(k: float):
    """Secant ogive: the circle through (0, 0) and (L, R) whose highest point lies L / k aft of the tip."""
    x0 = L / k
    y0 = (R**2 + L**2 - 2 * x0 * L) / (2 * R)
    return lambda x: np.sqrt(np.maximum(x0**2 + y0**2 - (x - x0) ** 2, 0.0)) + y0


def haack(c: float):
    def r(x):
        t = np.arccos(1 - 2 * x / L)
        return R * np.sqrt((t - np.sin(2 * t) / 2 + c * np.sin(t) ** 3) / np.pi)
    return r


FAMILIES = [
    ("conical", None, lambda x: R * x / L),
    ("ogive", 1.0, lambda x: np.sqrt(RHO**2 - (L - x) ** 2) + R - RHO),
    ("ogive", 0.6, arc_through_tip_and_base(0.6)),
    ("elliptical", None, lambda x: R * np.sqrt(1 - (1 - x / L) ** 2)),
    ("haack", 0.0, haack(0.0)),
    ("haack", 1 / 3, haack(1 / 3)),
    ("parabolic", 1.0, lambda x: R * (2 * x / L - (x / L) ** 2)),
    ("parabolic", 0.75, lambda x: R * (2 * x / L - 0.75 * (x / L) ** 2) / 1.25),
    ("power", 0.5, lambda x: R * np.sqrt(x / L)),
    ("power", 0.62, lambda x: R * (x / L) ** 0.62),
]


def pieces_of(mesh):
    return find_pieces(mesh[0], measure_outline(*mesh))


@pytest.mark.parametrize("shape, param, radius", FAMILIES, ids=lambda v: None if callable(v) else str(v))
def test_nose_family_is_recognised(shape, param, radius):
    tube, nose = pieces_of(pm.nose_on_tube(radius, L, R, 500.0))
    assert (tube.kind, nose.kind, nose.shape) == ("tube", "nose", shape) and nose.misfit < 3e-4
    if param is not None:
        assert nose.param == pytest.approx(param, abs=2e-3)
    assert np.ptp(tube.z) == pytest.approx(500.0, abs=0.1) and np.ptp(nose.z) == pytest.approx(L, abs=0.1)
    np.testing.assert_allclose(np.interp(L - np.linspace(1, L, 50), nose.z - 500.0, nose.r), radius(np.linspace(1, L, 50)), atol=0.05)


def test_tip_radius_of_a_blunted_cone():
    tip, half_angle = 6.0, np.arctan(R / L)
    x0, y0 = tip * (1 - np.sin(half_angle)), tip * np.cos(half_angle)       # where the sphere touches the cone
    length = x0 + (R - y0) / np.tan(half_angle)
    x = np.r_[tip * (1 - np.cos(np.linspace(0, np.pi / 2 - half_angle, 30))), np.linspace(x0, length, 20)[1:]]
    r = np.where(x <= x0, np.sqrt(np.maximum(2 * tip * x - x**2, 0.0)), y0 + (x - x0) * np.tan(half_angle))
    _, nose = pieces_of(pm.lathe(np.r_[0.0, 300.0 + length - x[::-1]], np.r_[R, r[::-1]]))
    assert (nose.kind, nose.shape) == ("nose", "conical")
    assert nose.tip_radius == pytest.approx(tip, abs=0.02)


@pytest.mark.parametrize("facets", [12, 16, 24])
def test_a_coarse_mesh_still_gives_the_diameter_of_its_corners(facets):
    tube, nose = pieces_of(pm.nose_on_tube(FAMILIES[1][2], L, R, 500.0, facets, slices=12))
    assert tube.r[0] == pytest.approx(R, rel=1e-9) and np.ptp(tube.z) == pytest.approx(500.0, rel=1e-6)
    assert nose.shape == "ogive" and nose.param == pytest.approx(1.0, abs=5e-3)


def test_the_rim_of_an_open_shell_is_exact():
    """A tube modelled as a surface without thickness ends in edges that belong to one face only."""
    v, f = pm.lathe(np.array([0.0, 500.0]), np.array([R, R]), 20)
    outline = measure_outline(v, f[np.ptp(v[f][:, :, 2], axis=1) > 0])
    assert (outline.rings.z.tolist(), outline.rings.count.tolist()) == ([0.0, 500.0], [20, 20])
    [tube] = find_pieces(v, outline)
    assert tube.r[0] == pytest.approx(R, rel=1e-9)


def test_steps_flares_and_grooves():
    #                 tail cone    booster         groove between tubes       flare        payload    shoulder step   nose
    z = np.array([0.0, 40.0, 41.0, 300.0, 300.001, 300.5, 300.501, 420.0, 470.0, 600.0, 600.001, 650.0, 650.001, 800.0])
    r = np.array([15.0, 20.0, 20.0, 20.0, 17.0, 17.0, 20.0, 20.0, 30.0, 30.0, 25.0, 25.0, 24.0, 0.0])
    found = pieces_of(pm.lathe(z, r))
    assert [(p.kind, p.shape) for p in found] == [
        ("transition", "conical"), ("tube", "conical"), ("transition", "conical"), ("tube", "conical"), ("tube", "conical"), ("nose", "conical")]
    ends = [(p.z[0], p.z[-1], p.r[0], p.r[-1]) for p in found]
    np.testing.assert_allclose(ends, [(0, 40, 15, 20), (40, 420, 20, 20), (420, 470, 20, 30), (470, 600, 30, 30), (600, 650, 25, 25), (650, 800, 24, 0)], atol=2e-3)


def test_an_unusual_profile_keeps_its_shape():
    wavy = lambda x: R * (x / L) ** 0.7 + 1.5 * np.sin(3 * np.pi * x / L)  # noqa: E731
    found = pieces_of(pm.nose_on_tube(wavy, L, R, 500.0))
    x = np.linspace(2, L - 2, 50)
    profile = np.interp(500.0 + L - x, np.concatenate([p.z for p in found]), np.concatenate([p.r for p in found]))
    np.testing.assert_allclose(profile, wavy(x), atol=0.1)


# --- axis -------------------------------------------------------------------------------------

BODY = pm.nose_on_tube(FAMILIES[1][2], L, R, 500.0, 48, 30)
FINS = [pm.fin(100, 50, 60, 40, 3, R, 0, roll) for roll in (10, 130, 250)]
TURN = trimesh.transformations.rotation_matrix(2.1, [0.3, -0.5, 0.7])[:3, :3]
SHIFT = np.array([300.0, -200.0, 50.0])


def test_axis_of_a_tilted_rocket_with_fins():
    v, f = pm.joined([BODY, *FINS])
    axis = find_axis(v @ TURN.T + SHIFT, f)
    assert abs(axis.direction @ TURN[:, 2]) == pytest.approx(1.0, abs=1e-14)
    assert np.linalg.norm(np.cross(axis.point - SHIFT, TURN[:, 2])) < 1e-9


def test_axis_survives_heavy_parts_beside_it():
    """Two boosters of the same diameter and a big box weigh more than the core but do not share its axis."""
    boosters = [(BODY[0] * 0.95 + [x, 0, 0], BODY[1]) for x in (-62.0, 62.0)]
    v, f = pm.joined([BODY, *boosters, (pm.box(80, 40, 150)[0] + [0, 60, 200], pm.box(1, 1, 1)[1])])
    axis = find_axis(v, f)
    assert abs(axis.direction[2]) == pytest.approx(1.0, abs=1e-9) and np.hypot(*axis.point[:2]) < 1e-6


def test_axis_when_the_fins_have_the_largest_triangles():
    """A mesh with triangles of nearly one size: looking at the 20,000 largest only would show nothing but fins."""
    body = pm.nose_on_tube(FAMILIES[1][2], L, R, 500.0, 128, 120)
    fins = []
    for roll in np.arange(8) * 45.0:
        v, f = pm.fin(100, 100, 100, 0, 3, R, 0, roll)
        for _ in range(5):
            v, f = trimesh.remesh.subdivide(v, f)
        fins.append((v, f))
    axis = find_axis(*pm.joined([body, *fins]))
    assert abs(axis.direction[2]) == pytest.approx(1.0, abs=1e-9) and np.hypot(*axis.point[:2]) < 1e-3 * R
    outside = 2 * np.pi * R * (500.0 + 0.66 * L)
    assert axis.support == pytest.approx(outside / (outside + 8 * 2 * (100 * 100 + 100 * 3)), abs=0.03), "the body's share of the area"


def test_axis_of_a_mesh_full_of_holes():
    v, f = pm.joined([BODY, *FINS])
    rng = np.random.default_rng(1)
    f = f[rng.random(len(f)) > 0.2]
    axis = find_axis(v @ TURN.T + SHIFT, f)
    assert np.degrees(np.arccos(min(1.0, abs(axis.direction @ TURN[:, 2])))) < 0.01
    assert np.linalg.norm(np.cross(axis.point - SHIFT, TURN[:, 2])) < 0.003 * R


def test_axis_along_a_file_axis_is_exact():
    v, f = BODY
    axis = find_axis(np.float32(v[:, [2, 0, 1]]).astype(float), f)          # the precision of an STL file
    assert np.abs(axis.direction).tolist() == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("direction", [(0, 0, 1), (0, 0, -1), (1, 0, 0), (0.2, -0.7, -0.4)])
def test_frame_along_is_a_rotation_onto_the_direction(direction):
    d = np.array(direction, float) / np.linalg.norm(direction)
    axes = frame_along(d)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-14)
    assert np.linalg.det(axes) == pytest.approx(1.0)
    np.testing.assert_allclose(axes[:, 2], d, atol=1e-14)
    np.testing.assert_allclose(Frame(axes, SHIFT).points(SHIFT + 3 * d), [0, 0, 3], atol=1e-12)


# --- which end is the nose ----------------------------------------------------------------------


@pytest.mark.parametrize("flip", [False, True])
def test_nose_end(flip):
    v, f = pm.joined([BODY, *FINS])
    score, reasons = nose_evidence(measure_outline(v * [1, 1, -1] if flip else v, f), [])
    assert score * (-1 if flip else 1) > 5
    assert "one end is pointed and the other cut off flat" in reasons and "fins sit near the other end and sweep toward it" in reasons


def test_nose_end_with_a_long_boat_tail():
    """The tail tapers for longer than the nose, but the fins tell."""
    v, f = pm.joined([pm.lathe(np.array([0.0, 150.0, 600.0, 690.0]), np.array([18.0, R, R, 0.0])), *[pm.fin(100, 50, 60, 40, 3, R, 160, roll) for roll in (0, 120, 240)]])
    assert nose_evidence(measure_outline(v, f), [])[0] > 2


def test_a_thin_lower_stage_is_not_a_long_nose():
    v, f = pm.lathe(np.array([0.0, 400.0, 400.001, 700.0, 800.0]), np.array([0.5 * R, 0.5 * R, R, R, 0.0]))
    assert nose_evidence(measure_outline(v, f), [])[0] > 4
    assert nose_evidence(measure_outline(v * [1, 1, -1], f), [])[0] < -4
    canards = [pm.fin(60, 30, 50, -10, 3, R, 620, roll) for roll in (0, 90, 180, 270)]          # near the nose, and swept toward it
    assert nose_evidence(measure_outline(*pm.joined([(v, f), *canards])), [])[0] > 2


def test_the_reasons_do_not_claim_what_speaks_against_the_choice():
    canards = [pm.fin(60, 30, 50, -40, 3, R, 440, roll) for roll in (0, 90, 180, 270)]
    outline = measure_outline(*pm.joined([BODY, *canards]))
    score, reasons = nose_evidence(outline, [10.0])
    assert score > 0 and reasons == ["one end is pointed and the other cut off flat", "although the fins suggest the opposite", "although a part at the other end is called nose"]
    assert nose_evidence(outline, [690.0])[1][-1] == "a part there is called nose"


def test_sweep_is_that_of_one_set_of_fins_not_the_distance_between_two():
    """The larger fins are ahead of the smaller ones; both sweep aft."""
    large = [pm.fin(100, 50, 60, 40, 3, R, 380, roll) for roll in (0, 120, 240)]
    small = [pm.fin(60, 30, 25, 20, 3, R, 0, roll) for roll in (0, 120, 240)]
    alone, both = (nose_evidence(measure_outline(*pm.joined([BODY, *large, *more])), [])[0] for more in ([], small))
    assert alone > 4 and both > alone, "fins at the tail can only add to the evidence"


def test_the_boat_tail_of_a_booster_without_a_nose_is_not_its_nose():
    v, f = pm.lathe(np.array([0.0, 60.0, 460.0]), np.array([0.7 * R, R, R]))
    fins = [pm.fin(100, 50, 60, 40, 3, R, 60, roll) for roll in (0, 120, 240)]
    assert nose_evidence(measure_outline(*pm.joined([(v, f), *fins])), [])[0] > 3
    assert abs(nose_evidence(measure_outline(v, f), [])[0]) < 1.3, "without fins it is worth a question"


def test_a_plain_tube_has_no_nose_end_unless_a_name_tells():
    tube = pm.lathe(np.array([0.0, 500.0]), np.array([R, R]))
    outline = measure_outline(*tube)
    assert nose_evidence(outline, []) == (pytest.approx(0.0, abs=1e-6), [])
    assert nose_evidence(outline, [480.0])[0] > 2 and nose_evidence(outline, [20.0])[0] < -2


# --- what surrounds or hides the body -----------------------------------------------------------


def test_body_radius_behind_a_ring_of_tube_fins():
    """Six tubes as wide as the body hide all of it from outside."""
    ring = [(pm.lathe(np.array([20.0, 120.0]), np.array([R, R]))[0] + [2 * R * np.cos(a), 2 * R * np.sin(a), 0], pm.lathe(np.array([0.0, 1.0]), np.array([1.0, 1.0]))[1])
            for a in np.arange(6) * np.pi / 3]
    v, f = pm.joined([BODY, *ring])
    outline = measure_outline(v, f)
    np.testing.assert_allclose(outline.r[(outline.z > 1) & (outline.z < 490)], R, rtol=3e-3)
    assert [p.kind for p in find_pieces(v, outline)] == ["tube", "nose"]


def test_a_square_hull_becomes_the_circle_of_equal_area():
    v, f = pm.joined([pm.box(40, 40, 300), (pm.lathe(np.array([150.0, 250.0]), np.array([20.0, 0.0])))])
    outline = measure_outline(v, f)
    np.testing.assert_allclose(outline.r[(outline.z > -140) & (outline.z < 140)], 40 / np.sqrt(np.pi), rtol=2e-3)
    assert outline.round_share == pytest.approx(0.25, abs=0.02)
