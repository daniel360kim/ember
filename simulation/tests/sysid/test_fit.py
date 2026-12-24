"""The statistics of a calibration, on a rocket that takes milliseconds to simulate."""

import numpy as np
import pytest
from toy_rocket import BLOCK, CLOCK, PATHS, PROCESSES, SPREAD, fly, record, simulate

from ember_sim.sysid.errors import Channel, ErrorModel, Process, lasting, motion
from ember_sim.sysid.fit import fit

FREE = dict(low=np.full(3, -np.inf), high=np.full(3, np.inf))


def estimate(channels, quantities, precision=1.0, **kw):
    return fit(lambda z: simulate(z, quantities), channels, PROCESSES, BLOCK, np.full(3, precision), **{**FREE, **kw})


def test_exact_records_give_exact_answers():
    """Up to a common factor on thrust, drag and mass, which changes nothing."""
    z = np.array([0.8, -1.2, 0.5])
    f = estimate(record(z, "ha", np.random.default_rng(0), noise={"h": 1e-4, "a": 1e-4}), "ha", precision=1e-6)
    assert f.converged and f.iterations <= 8
    per_mass = lambda z: (SPREAD * z)[:2] - (SPREAD * z)[2]  # noqa: E731
    np.testing.assert_allclose(per_mass(f.z), per_mass(z), atol=1e-4)


def test_what_the_record_does_not_show_stays_where_it_was():
    """Without drag only the ratio of thrust and mass counts."""
    weightless = lambda z: np.exp(z * SPREAD) * [1.0, 0.0, 1.0]  # noqa: E731
    height, _ = fly(weightless(np.array([[1.0, 0.0, -1.0]])))
    f = fit(lambda z: fly(weightless(z))[0], [Channel("h", height[0], 0.1, {"force": PATHS["h"]})], PROCESSES, BLOCK, np.ones(3), **FREE)
    ratio, sum_ = SPREAD * [1, 0, -1], np.array([SPREAD[2], 0, SPREAD[0]]) / np.hypot(SPREAD[0], SPREAD[2])
    assert ratio @ f.z == pytest.approx(SPREAD[0] + SPREAD[2], rel=1e-3), "the ratio is known"
    assert np.sqrt(ratio @ f.covariance @ ratio) < 0.002
    assert abs(sum_ @ f.z) < 0.1 and np.sqrt(sum_ @ f.covariance @ sum_) == pytest.approx(1.0, abs=0.1), "the rest is what was known before"
    assert f.z[1] == pytest.approx(0.0, abs=1e-6) and f.deviation[1] == pytest.approx(1.0, rel=1e-3)


def test_single_values_far_off_do_little_harm():
    rng, z = np.random.default_rng(1), np.array([-0.5, 1.0, 0.3])
    clean = record(z, "h", rng)
    spoilt = clean[0].value.copy()
    spoilt[[20, 45, 46, 80]] += [300.0, -150.0, -150.0, 90.0]
    a, b = estimate(clean, "h"), estimate([Channel("h", spoilt, 1.0, clean[0].paths)], "h")
    assert np.abs(a.z - b.z).max() < 0.3 * a.deviation.max()
    assert (b.outliers[[20, 45, 46, 80]] < 0.01).all() and np.median(b.outliers) > 0.8


def test_limits_are_kept():
    f = estimate(record(np.array([2.0, 0.0, 0.0]), "ha", np.random.default_rng(0)), "ha", low=np.full(3, -1.0), high=np.full(3, 0.5))
    assert f.z[0] == 0.5 and (f.z >= -1.0).all() and f.converged


def test_flights_that_fail_are_avoided():
    def fragile(z):
        return np.where((z[:, :1] > 1.05), np.nan, simulate(z, "h"))

    z = np.array([1.0, 0.0, 0.0])
    f = fit(fragile, record(z, "h", np.random.default_rng(3), noise={"h": 0.01, "a": 0.0}), PROCESSES, BLOCK, np.array([1e-4, 1e4, 1e4]), **FREE)
    assert f.z[0] == pytest.approx(1.0, abs=0.02)


def test_a_start_without_direction():
    """A quantity that only depends on the square of an unknown has no slope at zero."""
    square = lambda z: (100.0 - 5.0 * z[:, :1] ** 2) * np.linspace(0, 1, 50)  # noqa: E731
    channel = Channel("h", square(np.array([[1.5]]))[0], 0.01, {"force": np.zeros((50, 50))})
    f = fit(square, [channel], PROCESSES, BLOCK, np.ones(1) * 1e-3, low=np.array([-8.0]), high=np.array([8.0]))
    assert abs(f.z[0]) == pytest.approx(1.5, abs=0.01)


def test_progress_can_end_the_fit():
    seen = []
    f = estimate(record(np.ones(3), "h", np.random.default_rng(0)), "h", progress=lambda f: seen.append(f.iterations) or True)
    assert seen == [1] and f.iterations == 1 and np.isfinite(f.deviation).all()


# --- error and noise --------------------------------------------------------------------------


def test_strengths_are_found_in_what_the_unknowns_cannot_explain():
    rng, jacobian = np.random.default_rng(0), simulate(np.eye(3) * 0.1, "ha").T - simulate(np.zeros((1, 3)), "ha").T
    strong, weak = [], []
    for _ in range(5):
        for error, out in ((2.0, strong), (0.0, weak)):
            channels = record(np.zeros(3), "ha", rng, error=error)
            difference = np.concatenate([c.value for c in channels]) - simulate(np.zeros((1, 3)), "ha")[0] + 30.0 * jacobian[:, 0]
            out.append(ErrorModel.usual(channels, PROCESSES, BLOCK, np.zeros(3)).learn(difference, jacobian).settings["force"])
    assert np.median([s for s, _ in strong]) == pytest.approx(2.0, rel=0.3) and np.median([t for _, t in strong]) == pytest.approx(1.0, rel=0.7)
    assert np.median([s for s, _ in weak]) < 0.2


def test_the_error_of_a_sensor_does_not_pass_for_a_force():
    """A barometer that sways by some metres twice in a second. As a motion of the rocket that would take hundreds of m/s^2."""
    sway = Channel("h", simulate(np.zeros((1, 3)), "h")[0] + 4.0 * np.sin(2 * np.pi * 1.2 * CLOCK), 0.3, {"force": PATHS["h"], "vents": np.eye(len(CLOCK))})
    f = fit(lambda z: simulate(z, "h"), [sway], {**PROCESSES, "vents": Process(1.0, 0.3)}, BLOCK, np.ones(3), **FREE)
    assert f.errors.settings["force"][0] < 1.0 and 1.0 < f.errors.settings["vents"][0] < 8.0
    courses = f.errors.explain((sway.value - f.simulated)[:, None])
    assert np.abs(courses["vents"]).max() > 2.0 and np.abs(PATHS["h"] @ courses["force"]).max() < 2.0


def test_errors_that_are_known_beforehand():
    """The best estimate for a straight line through values whose errors last, by the textbook formula, and as uncertain as that says."""
    rng, n = np.random.default_rng(0), 60
    sway, paths = {"sway": Process(0.5, 2.0, known=True)}, {"sway": np.diag(np.linspace(0.5, 2.0, n))}
    slopes = np.column_stack([np.ones(n), np.linspace(-1.0, 1.0, n), np.sin(np.arange(n) / 3.0)])
    factor = lasting(Channel("x", np.zeros(n), 0.1, paths), sway, BLOCK)
    exact = np.linalg.inv(slopes.T @ np.linalg.solve(factor @ factor.T, slopes) + np.eye(3))
    errors, apart = [], []
    for _ in range(25):
        z = rng.standard_normal(3)
        channel = Channel("x", slopes @ z + factor @ rng.standard_normal(n), 0.1, paths, known=True)
        f = fit(lambda q: q @ slopes.T, [channel], sway, BLOCK, np.ones(3), **FREE)
        errors.append((f.z - z) / f.deviation)
        apart.append((f.z - exact @ slopes.T @ np.linalg.solve(factor @ factor.T, channel.value)) / np.sqrt(np.diag(exact)))
        assert f.errors.settings == {} and np.abs(f.mean - f.z).max() < f.deviation.max(), "there is nothing to learn, and both ways to look at it agree"
    assert np.sqrt(np.mean(np.square(apart))) < 0.4, "being robust costs a little"
    assert 0.8 < np.sqrt(np.mean(np.square(errors))) < 1.2


def test_an_error_that_acts_like_an_unknown():
    """The gain of a channel comes and goes by a tenth. However exact the record is, the gain is not known better than the mean of that."""
    rng, n, time, strength = np.random.default_rng(0), 100, 1.0, 0.1
    signal = np.sin(np.arange(n) / 4.0)
    drift = np.linalg.cholesky(strength**2 * np.exp(-BLOCK * np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / time))
    processes, errors, claimed = {"gain": Process(strength, time, known=True)}, [], []
    for _ in range(25):
        z = rng.standard_normal(1)
        value = signal * (0.2 * z + drift @ rng.standard_normal(n)) + 0.001 * rng.standard_normal(n)
        channel = Channel("x", value, 0.001, {"gain": np.eye(n)}, known=True, alike={"gain": (0, 1.0 / 0.2)})
        f = fit(lambda q: 0.2 * q * signal, [channel], processes, BLOCK, np.ones(1), low=np.array([-9.0]), high=np.array([9.0]))
        errors.append((f.z - z) / f.deviation)
        claimed.append(0.2 * f.deviation[0])
    assert np.median(claimed) == pytest.approx(strength * np.sqrt(2 * time / (n * BLOCK)), rel=0.25)
    assert 0.7 < np.sqrt(np.mean(np.square(errors))) < 1.35


def test_a_jump_that_comes_a_little_early():
    """The burn ends at another time than the unknown can say to a hundredth of a second. The jump then is off by a lot, but tells the time only roughly."""
    time, noise = np.linspace(0.05, 9.95, 100), 0.05
    burn = lambda q, late=0.0: 50.0 * np.clip((3.0 + 0.2 * q[:, :1] + late - time) / 0.1 + 0.5, 0.0, 1.0)  # noqa: E731
    rng, errors, claimed = np.random.default_rng(0), [], []
    for _ in range(20):
        z, late = rng.standard_normal((1, 1)), 0.05 * rng.standard_normal()
        channel = Channel("a", burn(z, late)[0] + noise * rng.standard_normal(100), noise, {"force": np.eye(100)}, timing=0.1 / 0.1)
        f = fit(burn, [channel], {"force": Process(0.01, 1.0)}, 0.1, np.ones(1), low=np.array([-9.0]), high=np.array([9.0]))
        errors.append((f.z - z[0]) / f.deviation)
        claimed.append(0.2 * f.deviation[0])
    assert 0.02 < np.median(claimed) < 0.1 and np.abs(errors).max() < 4.0 and np.sqrt(np.mean(np.square(errors))) < 1.4


def test_the_covariance_is_what_the_formula_says():
    """Against matrices of full size, for settings that are given."""
    rng = np.random.default_rng(0)
    channels = record(np.zeros(3), "ha", rng, error=1.0)
    model = ErrorModel.usual(channels, PROCESSES, BLOCK, np.ones(3))
    lag = np.abs(np.subtract.outer(CLOCK, CLOCK))
    path, noise = np.vstack([PATHS["h"], PATHS["a"]]), np.repeat([1.0, 0.5], len(CLOCK))
    full = path @ np.exp(-lag) @ path.T + np.diag(noise**2)
    jacobian = rng.standard_normal((2 * len(CLOCK), 3))
    np.testing.assert_allclose(model.information(jacobian), jacobian.T @ np.linalg.solve(full, jacobian), rtol=1e-8)
    difference = rng.multivariate_normal(np.zeros(len(full)), full)
    probable = model.explain(difference[:, None])["force"][:, 0]
    np.testing.assert_allclose(probable, np.exp(-lag) @ path.T @ np.linalg.solve(full, difference), rtol=1e-6, atol=1e-9)
    draws = model.explain(np.repeat(difference[:, None], 4000, axis=1), rng)["force"].T
    np.testing.assert_allclose(draws.mean(axis=0), probable, atol=0.05)
    left = np.exp(-lag) - np.exp(-lag) @ path.T @ np.linalg.solve(full, path @ np.exp(-lag))
    np.testing.assert_allclose(draws.std(axis=0), np.sqrt(np.diag(left)), rtol=0.1)


def test_motion_is_that_of_a_body_with_drag():
    """A push of 2 m/s^2 for one interval, against the flight of the toy rocket."""
    push = np.zeros(round(CLOCK[-1] / 0.02) + 3)
    push[100:105] = 2.0
    usual, pushed = fly(np.ones((1, 3))), fly(np.ones((1, 3)), push)
    np.testing.assert_allclose(PATHS["h"][:, 20] * 2.0, (pushed[0] - usual[0])[0], atol=0.02)
    np.testing.assert_allclose(PATHS["a"][:, 20] * 2.0, (pushed[1] - usual[1])[0], atol=0.02)
    felt, speed, distance = motion(0.1, np.zeros(30))
    assert (felt == np.eye(30)).all() and speed[-1, 0] == pytest.approx(0.1) and distance[-1, 0] == pytest.approx(0.1 * 2.9, rel=0.01)


# --- are the uncertainties right? ---------------------------------------------------------------


def normalised_errors(quantities, error, draws, seed):
    rng, out = np.random.default_rng(seed), []
    for _ in range(draws):
        z = rng.standard_normal(3)
        f = estimate(record(z, quantities, rng, error=error), quantities)
        out.append((f.z - z) / f.deviation)
    return np.array(out)


def test_uncertainties_have_the_right_size():
    errors = normalised_errors("ha", 1.0, 5, 0)
    assert 0.4 < np.sqrt(np.mean(errors**2)) < 1.6, "the slow test below looks closer"


@pytest.mark.slow
@pytest.mark.parametrize("quantities, error", [("ha", 1.0), ("ha", 0.0), ("h", 3.0)])
def test_intervals_hold_the_truth_as_often_as_they_say(quantities, error):
    errors = normalised_errors(quantities, error, 80, 1)
    inside = np.mean(np.abs(errors) < 1.96, axis=0)
    assert (inside > 0.88).all() and 0.93 <= inside.mean() < 0.995, f"95 percent intervals hold {inside}"
