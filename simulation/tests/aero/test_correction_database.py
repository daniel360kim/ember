"""Blending samples of a better source over the engineering model."""

import numpy as np
import pytest
from test_model_shapes import loads, model_rocket

from ember_sim.aero import AeroDatabase, AeroPoint, build_aero, static_coefficients
from ember_sim.aero.coefficients import coefficients_at
from ember_sim.aero.correction import FADE_ALPHA, FADE_MACH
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


def test_damping_still_comes_from_the_engineering_model(corrected, plain):
    """The database knows steady flight only; what rates add does not change."""
    v, w, cg = (3.0, 0.0, 150.0), (0.0, 2.0, 1.0), (0.0, 0.0, 0.2)
    added = [loads(m, v, w, cg).moment_b - loads(m, v, (0.0, 0.0, 0.0), cg).moment_b for m in (plain, corrected)]
    np.testing.assert_allclose(added[1], added[0], rtol=0.03)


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
