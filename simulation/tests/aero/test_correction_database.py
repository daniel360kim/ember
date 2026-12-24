"""Blending samples of a better source over the engineering model."""

from dataclasses import replace

import numpy as np
import pytest
from test_model_shapes import air, loads, model_rocket, rocket

from ember_sim.aero import AeroDatabase, AeroPoint, build_aero, drag_breakdown, static_coefficients
from ember_sim.aero.build import _inviscid_model
from ember_sim.aero.coefficients import coefficients_at
from ember_sim.aero.correction import FADE_ALPHA, FADE_MACH
from ember_sim.geometry.mesh import skin_mesh
from ember_sim.geometry.model import DragItem, TriMesh
from ember_sim.spec.vehicle import AeroOptions

NAMES = ("ca", "cn", "cm", "cl")


@pytest.fixture(scope="module")
def shape():
    return model_rocket()


@pytest.fixture(scope="module")
def plain(shape):
    return build_aero(shape)


def truth(plain, mach, alpha):
    """A made-up better source: smooth, and off the engineering model by 5 to 25 percent."""
    c = static_coefficients(plain, mach, alpha)
    return {"ca": c["ca"] * (1.1 + 0.1 * mach) + 0.05 * np.sin(2 * alpha), "cn": c["cn"] * (0.9 - 0.1 * mach + 0.2 * alpha),
            "cm": c["cm"] * (0.85 + 0.1 * alpha), "cl": 0.01 + 0.0 * mach}


def sample(shape, plain, mach, alpha, **options) -> AeroDatabase:
    """Database with one point per entry of ``mach`` and ``alpha``."""
    c = truth(plain, mach, alpha)
    d = AeroDatabase.for_geometry(shape)
    d.points = [AeroPoint(float(mach[i]), float(alpha[i]), **{k: float(c[k][i]) for k in NAMES}, **options) for i in range(len(mach))]
    return d


@pytest.fixture(scope="module")
def grid(shape, plain):
    mach, alpha = (a.ravel() for a in np.meshgrid([0.3, 0.6, 0.9, 1.2], np.radians([0.0, 2.0, 5.0, 10.0, 15.0]), indexing="ij"))
    return sample(shape, plain, mach, alpha)


@pytest.fixture(scope="module")
def corrected(shape, grid):
    return build_aero(shape, database=grid)


def test_samples_are_reproduced(corrected, grid):
    c = coefficients_at(corrected, grid.points)
    for name in NAMES:
        np.testing.assert_allclose(c[name], grid.array(name), rtol=1e-4, atol=2e-4, err_msg=name)


def test_between_the_samples(corrected, plain):
    """Most of the error is gone at conditions nobody sampled."""
    rng = np.random.default_rng(0)
    mach, alpha = rng.uniform(0.3, 1.2, 300), rng.uniform(np.radians(1.0), np.radians(15.0), 300)
    exact, before, after = truth(plain, mach, alpha), static_coefficients(plain, mach, alpha), static_coefficients(corrected, mach, alpha)
    for name in ("ca", "cn", "cm"):
        rms = lambda c: np.sqrt(np.mean((c[name] - exact[name]) ** 2))  # noqa: E731
        assert rms(after) < 0.05 * rms(before), name


def test_correction_ends_with_the_samples(corrected, plain):
    """Full strength down to rest, gone 10 deg and Mach 0.2 beyond the last sample, no steps."""
    change = lambda mach, alpha: static_coefficients(corrected, mach, alpha)["ca"] - static_coefficients(plain, mach, alpha)["ca"]  # noqa: E731
    assert change(0.02, 0.0) == pytest.approx(float(change(0.3, 0.0)), rel=1e-3)
    assert abs(change(0.6, np.radians(15.0) + FADE_ALPHA)) < 1e-9
    assert abs(change(1.2 + FADE_MACH, 0.05)) < 1e-9
    assert abs(change(0.6, np.pi)) < 1e-9
    assert np.abs(np.diff(change(0.6, np.linspace(0.0, 0.6, 400)))).max() < 0.03 * abs(change(0.6, 0.0))
    assert np.abs(np.diff(change(np.linspace(0.0, 1.6, 800), 0.05))).max() < 0.03 * abs(change(1.2, 0.05))


def test_supersonic_samples_say_nothing_about_low_speed(shape, plain):
    model = build_aero(shape, database=sample(shape, plain, np.array([1.5, 1.5]), np.radians([0.0, 4.0])))
    alpha = np.radians(3.0)
    assert float(static_coefficients(model, 0.8, alpha)["cn"]) == pytest.approx(float(static_coefficients(plain, 0.8, alpha)["cn"]), rel=1e-9)
    assert float(static_coefficients(model, 1.5, alpha)["cn"]) != pytest.approx(float(static_coefficients(plain, 1.5, alpha)["cn"]), rel=0.02)


def test_panel_samples_leave_viscous_loads_in_place(shape, plain):
    """A panel method knows attached flow only. Two samples pull the slope to its own, but the crossflow
    drag of the body and the vortex lift of the fins, a third of the force at 12 deg, stay."""
    from ember_sim.aero.panel import panel_database

    slope = lambda m: float(static_coefficients(m, 0.3, 0.0)["cn_alpha"])  # noqa: E731
    potential = panel_database(shape, [0.3], np.radians([0.0, 4.0, 12.0]), resolution=1000)
    model = build_aero(shape, database=AeroDatabase(potential.ref_area, potential.ref_diameter, potential.points[:2], potential.geometry))
    panel = potential.points[1].cn / np.sin(potential.points[1].alpha)
    assert slope(plain) > 1.04 * panel, "this rocket is one where the two differ"
    assert slope(model) == pytest.approx(panel, rel=0.035), "the boundary layer's share of the body's lift is kept, too"
    steep = [float(static_coefficients(m, 0.3, potential.points[2].alpha)["cn"]) for m in (plain, model)]
    assert steep[1] == pytest.approx(steep[0], rel=0.05) and steep[1] > 1.3 * potential.points[2].cn


def test_nothing_is_corrected_where_an_inviscid_source_agrees(shape, plain):
    """Samples that repeat the model's own potential flow change nothing, also behind a steep
    boat-tail and with a launch lug, neither of which such a source can judge."""
    g = rocket(0.1, 0.025, 0.3, [replace(shape.fins[0], z_root_le=0.06)], boattail=(0.02, 0.012),
               items=[DragItem("lug", "protuberance", 0.2, 2e-5, 1.0, lateral=(0.015, 0.0))])
    flying = build_aero(g)
    mach, alpha = np.array([0.3, 0.3, 0.7]), np.radians([2.0, 8.0, 5.0])
    c = static_coefficients(_inviscid_model(g, AeroOptions(), flying.tables.body), mach, alpha)
    points = [AeroPoint(m, a, np.nan, float(c["cn"][i]), float(c["cm"][i]), source="euler") for i, (m, a) in enumerate(zip(mach, alpha))]
    model = build_aero(g, database=AeroDatabase(g.ref_area, g.ref_diameter, points))
    v = 100.0 * np.stack([np.sin(alpha), 0.0 * alpha, np.cos(alpha)], axis=1)
    for a, b in zip(vars(loads(model, v, cg=(0.0, 0.0, 0.2))).values(), vars(loads(flying, v, cg=(0.0, 0.0, 0.2))).values()):
        if not isinstance(a, dict):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)


def test_lattice_boltzmann_keeps_the_crossflow_drag_of_a_bare_body():
    """At the Reynolds number of a flight its air slips along the walls and stays on a smooth body, whose crossflow drag is
    then missing from the sample, not from the rocket. Where it has resolved the boundary layer its word counts."""
    g = rocket(0.15, 0.076, 0.8)
    plain, alpha = build_aero(g), np.radians(4.0)
    seen = static_coefficients(_inviscid_model(g, AeroOptions(), plain.tables.body), 0.1, alpha)
    sample = lambda **meta: AeroPoint(0.1, alpha, 0.3, float(seen["cn"]), float(seen["cm"]), source="lbm", meta=meta)  # noqa: E731
    slipping, resolved = (build_aero(g, database=AeroDatabase(g.ref_area, g.ref_diameter, [sample(friction_resolved=r)])) for r in (False, True))
    there, before, after = (static_coefficients(m, 0.1, alpha) for m in (resolved, plain, slipping))
    for name in ("ca", "cn", "cm"):
        assert float(after[name]) == pytest.approx(float(before[name]), rel=1e-6), name
    assert float(there["cn"]) == pytest.approx(float(seen["cn"]), rel=1e-4) and float(there["ca"]) == pytest.approx(0.3, rel=1e-4)
    assert float(before["cn"]) > 1.05 * float(seen["cn"]), "this body is one where it matters"


@pytest.mark.parametrize("source, meta", [("euler", {}), ("panel", {}), ("lbm", {"friction_resolved": False})])
def test_inviscid_samples_count_at_small_incidence_only(shape, plain, source, meta):
    """At 10 degrees flow leaves fins and body, of which such a solver knows nothing or only a part."""
    at = lambda m, a: float(static_coefficients(m, 0.3, a)["cn"])  # noqa: E731
    small, large = np.radians([4.0, 10.0])
    points = [AeroPoint(0.3, a, np.nan, 1.5 * at(plain, a), 4.0 * at(plain, a), source=source, meta=meta) for a in (small, large)]
    one, both, beyond = (build_aero(shape, database=AeroDatabase(shape.ref_area, shape.ref_diameter, p)) for p in (points[:1], points, points[1:]))
    for a in (np.radians(1.0), small, large):
        assert at(both, a) == pytest.approx(at(one, a), rel=1e-6) and at(beyond, a) == pytest.approx(at(plain, a), rel=1e-6)
    assert at(both, small) > 1.4 * at(plain, small)


@pytest.mark.parametrize("phi", [0.0, 0.7])
def test_side_force_acts_where_its_moment_says(shape, plain, phi):
    """``F_b = -q S (cn e + cy e')`` with e' a quarter turn ahead of the cross-flow e, and the side
    force at ``z = d cs / cy``."""
    d = sample(shape, plain, np.array([0.3]), np.array([0.1]), phi=phi, cy=0.3, cs=2.0)
    model = build_aero(shape, database=d)
    c = coefficients_at(model, d.points)
    assert c["cy"][0] == pytest.approx(0.3, rel=1e-6) and c["cs"][0] == pytest.approx(2.0, rel=1e-6)
    along, aside = np.array([np.cos(phi), np.sin(phi), 0.0]), np.array([-np.sin(phi), np.cos(phi), 0.0])
    same_air = air(viscosity=1.7894e-5 * 1.2 / 1.225 * 340.0 / 340.294)             # Reynolds number of the sample
    out = loads(model, 102.0 * (np.sin(0.1) * along + [0.0, 0.0, np.cos(0.1)]), cg=(0.0, 0.0, shape.ref_diameter * 2.0 / 0.3), state=same_air)
    force, moment = out.force_b[0].numpy(), out.moment_b[0].numpy()
    assert -force @ aside == pytest.approx(0.3 * float(out.aux["dynamic_pressure"]) * shape.ref_area, rel=1e-6)
    assert abs(moment @ along) < 1e-6 * abs(moment @ aside), "about its own point of action the side force turns nothing"


def test_powered_drag_is_compared_with_powered_drag(shape, plain):
    """With the nozzle size a sample taken with the motor burning corrects the drag, of the coast, too."""
    area = 0.6 * plain.tables.base_area
    burning = AeroPoint(0.3, 0.0, 0.7, 0.0, 0.0, power_on=True, exhaust_area=area)
    model = build_aero(shape, database=AeroDatabase(shape.ref_area, shape.ref_diameter, [burning]))
    ca = lambda m, exhaust: float(static_coefficients(m, 0.3, 0.0, exhaust_area=exhaust)["ca"])  # noqa: E731
    assert ca(model, area) == pytest.approx(0.7, rel=1e-5)
    assert ca(model, 0.0) - ca(plain, 0.0) == pytest.approx(0.7 - ca(plain, area), rel=1e-4)


@pytest.mark.parametrize("degrees", [60.0, 90.0, 180.0])
def test_a_sample_at_large_incidence_stays_there(shape, plain, degrees):
    """How a rocket falls broadside says nothing about its slope, or its drag, flying straight."""
    alpha = np.radians(degrees)
    model = build_aero(shape, database=sample(shape, plain, np.array([0.3]), np.array([alpha])))
    straight, there = ([static_coefficients(m, 0.3, a) for m in (model, plain)] for a in (np.radians(3.0), alpha))
    for name in ("cn", "cm", "ca"):
        assert float(straight[0][name]) == pytest.approx(float(straight[1][name]), rel=1e-9), name
    assert float(there[0]["ca"]) == pytest.approx(float(truth(plain, 0.3, alpha)["ca"]), rel=1e-3, abs=1e-3)


def test_quoted_centre_of_pressure_is_the_corrected_one(shape, plain):
    """At zero incidence, too, where the stability margin is read off."""
    model = build_aero(shape, database=sample(shape, plain, np.array([0.3]), np.radians([2.0])))
    at_rest, near = static_coefficients(model, 0.3, np.radians([0.0, 0.1]))["z_cp"]
    assert at_rest == pytest.approx(near, rel=2e-3)
    assert abs(at_rest - float(static_coefficients(plain, 0.3, 0.0)["z_cp"])) > 0.02 * shape.ref_diameter


def test_damping_still_comes_from_the_engineering_model(corrected, plain):
    """The database knows steady flight only; what rates add does not change."""
    v, w, cg = (3.0, 0.0, 150.0), (0.0, 2.0, 1.0), (0.0, 0.0, 0.2)
    added = [loads(m, v, w, cg).moment_b - loads(m, v, (0.0, 0.0, 0.0), cg).moment_b for m in (plain, corrected)]
    np.testing.assert_allclose(added[1], added[0], rtol=0.03)


def test_the_drag_factor_of_a_vehicle_multiplies_all_of_the_drag(shape, plain, grid, corrected):
    """That of the samples as well, and nothing else."""
    mach, alpha = np.array([0.3, 0.75, 2.0]), np.radians([0.0, 7.0, 3.0])
    for database, usual in ((grid, corrected), (None, plain)):
        a, b = (static_coefficients(m, mach, alpha) for m in (build_aero(shape, AeroOptions(drag_factor=1.3), database), usual))
        np.testing.assert_allclose(a["ca"], 1.3 * b["ca"], rtol=1e-9)
        np.testing.assert_allclose(a["cn"], b["cn"], rtol=1e-9)
    total = [float(sum(sum(part.values()) for part in drag_breakdown(m, 0.3).values())[0]) for m in (build_aero(shape, AeroOptions(drag_factor=1.3)), plain)]
    assert total[0] == pytest.approx(1.3 * total[1]) and total[1] == pytest.approx(float(static_coefficients(plain, 0.3, 0.0)["ca"]), rel=1e-3)


def test_parameters_act_on_the_corrected_model(corrected):
    v, cg = (12.0, 0.0, 150.0), (0.0, 0.0, 0.2)
    base = loads(corrected, v, cg=cg)
    scaled = loads(corrected, v, cg=cg, params={"cn_scale": 0.8, "ca_scale": 1.3})
    np.testing.assert_allclose(scaled.force_b[0], base.force_b[0].numpy() * [0.8, 0.8, 1.3], rtol=1e-9)
    shifted = loads(corrected, v, cg=cg, params={"cp_shift": 0.02})
    assert float(shifted.aux["cp"] - base.aux["cp"]) == pytest.approx(0.02, rel=1e-6)


@pytest.mark.parametrize("count", [1, 2, 6])
def test_a_few_points_are_enough_to_help(shape, plain, count):
    """Any handful of points is taken as it is, and hit exactly."""
    rng = np.random.default_rng(count)
    mach, alpha = 0.2 + 0.25 * np.arange(count), rng.uniform(0.02, 0.4, count)
    database = sample(shape, plain, mach, alpha)
    c = coefficients_at(build_aero(shape, database=database), database.points)
    for name in NAMES:
        np.testing.assert_allclose(c[name], database.array(name), rtol=1e-4, atol=1e-4, err_msg=name)


def test_scattered_samples(shape, plain):
    """A Latin hypercube of 30 points removes most of the error in the region it covers."""
    rng = np.random.default_rng(1)
    n = 30
    mach, alpha = ((rng.permutation(n) + rng.uniform(size=n)) / n * span + start for span, start in ((1.6, 0.1), (0.5, 0.0)))
    model = build_aero(shape, database=sample(shape, plain, mach, alpha))
    mach, alpha = rng.uniform(0.2, 1.6, 500), rng.uniform(0.02, 0.45, 500)
    exact, before, after = truth(plain, mach, alpha), static_coefficients(plain, mach, alpha), static_coefficients(model, mach, alpha)
    for name in ("ca", "cn", "cm"):
        rms = lambda c: np.sqrt(np.mean((c[name] - exact[name]) ** 2))  # noqa: E731
        assert rms(after) < 0.25 * rms(before), name


def test_unknown_coefficients_are_left_alone(shape, plain):
    """A panel method gives no drag (NaN), and burning motors hide the base drag."""
    mach, alpha = np.array([0.3, 0.3]), np.radians([2.0, 6.0])
    no_drag = sample(shape, plain, mach, alpha)
    for p in no_drag.points:
        p.ca = float("nan")
    for database in (no_drag, sample(shape, plain, mach, alpha, power_on=True)):
        c = static_coefficients(build_aero(shape, database=database), 0.3, 0.06)
        assert float(c["ca"]) == pytest.approx(float(static_coefficients(plain, 0.3, 0.06)["ca"]), rel=1e-9)
        assert float(c["cn"]) == pytest.approx(float(truth(plain, 0.3, np.array(0.06))["cn"]), rel=0.02)


def test_roll_angles_are_averaged(shape, plain):
    low, high = (sample(shape, plain, np.array([0.3]), np.array([0.1]), phi=phi) for phi in (0.0, 0.5))
    low.points[0].cn, high.points[0].cn = 1.0, 1.2
    model = build_aero(shape, database=low.merged(high))
    # Not to the last digit: the engineering model has its own small dependence on roll angle.
    assert float(static_coefficients(model, 0.3, 0.1)["cn"]) == pytest.approx(1.1, rel=5e-3)


def test_other_reference_sizes(shape, grid, corrected):
    """Coefficients on another area and length mean the same forces."""
    other = AeroDatabase(2.0 * grid.ref_area, 0.5 * grid.ref_diameter, [], grid.geometry)
    model = build_aero(shape, database=other.merged(grid))
    c = [static_coefficients(m, 0.45, 0.1) for m in (model, corrected)]
    for name in NAMES:
        assert float(c[0][name]) == pytest.approx(float(c[1][name]), rel=1e-9, abs=1e-12)


def test_reynolds_number_goes_with_the_reference_diameter(shape, plain):
    """A sample that repeats the model changes nothing, also when its Reynolds number is on another length."""
    d, reynolds = shape.ref_diameter, 1e5
    ca = float(static_coefficients(plain, 0.3, 0.0, reynolds=reynolds)["ca"])
    other = AeroDatabase(shape.ref_area, 4.0 * d, [AeroPoint(0.3, 0.0, ca, 0.0, 0.0, reynolds=4.0 * reynolds)])
    for database in (other, AeroDatabase(shape.ref_area, d).merged(other)):
        corrected = build_aero(shape, database=database)
        assert float(static_coefficients(corrected, 0.3, 0.0)["ca"]) == pytest.approx(float(static_coefficients(plain, 0.3, 0.0)["ca"]), rel=1e-6)


def test_a_database_belongs_to_the_skin_it_was_computed_with(shape):
    """What a CAD model has beyond the body and fins recognised in it, such as a launch lug, counts as well."""
    skin = skin_mesh(shape)
    fatter = TriMesh(skin.vertices * [1.02, 1.0, 1.0], skin.faces)
    d = AeroDatabase.for_geometry(replace(shape, mesh=skin))
    assert d.matches(replace(shape, mesh=skin_mesh(shape)))
    assert not d.matches(replace(shape, mesh=fatter)) and not d.matches(shape)


def test_a_database_belongs_to_the_section_of_the_fins(shape):
    other = "airfoil" if shape.fins[0].section != "airfoil" else "square"
    assert not AeroDatabase.for_geometry(shape).matches(replace(shape, fins=[replace(f, section=other) for f in shape.fins]))


def test_wrong_databases_are_refused(shape, plain, grid):
    other = model_rocket(count=4)
    with pytest.raises(ValueError, match="different external shape"):
        build_aero(other, database=grid)
    assert build_aero(other, database=grid, check_geometry=False).correction is not None
    with pytest.raises(ValueError, match="contradict"):
        build_aero(shape, AeroOptions(cd_override=0.5), grid)
    bad = sample(shape, plain, np.array([0.3]), np.array([0.1]))
    bad.points[0].alpha = -0.1
    with pytest.raises(ValueError, match="out of range"):
        build_aero(shape, database=bad)
    assert build_aero(shape, database=AeroDatabase.for_geometry(shape)).correction is None, "an empty database changes nothing"
