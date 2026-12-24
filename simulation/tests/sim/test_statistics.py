"""Batch statistics against known distributions and scipy."""

import math

import numpy as np
import pytest
import torch
from scipy import stats

from ember_sim.core.param_defs import param_slice
from ember_sim.core.params import EpisodeParams
from ember_sim.sim.result import Flight, FlightEvent
from ember_sim.sim.statistics import (
    HEADLINES, PERCENTILES, altitude_bands, altitude_history, band_clock, batch_statistics, derived_events, headline_numbers, influences, landing_pattern, outcome,
    summary_row, wilson_interval,
)


def event(name, time=0.0, altitude=0.0, speed=0.0):
    return FlightEvent(name, time, altitude, speed)


@pytest.mark.parametrize("names, expected", [
    (["liftoff", "deploy", "landing"], "landed"), (["liftoff", "landing"], "ballistic"), (["no_liftoff"], "no_liftoff"), (["liftoff", "apogee"], "ended"),
    (["liftoff", "lost_control", "deploy", "landing"], "lost_control"), (["liftoff", "deploy", "timeout"], "timeout"), (["liftoff", "failed"], "failed"),
])
def test_outcome(names, expected):
    assert outcome([event(n, speed=20.0) for n in names]) == expected


def test_a_landing_on_a_motor_is_told_from_a_crash_by_its_speed():
    ends = [outcome([event("ignition"), event("burnout"), event("landing", speed=speed)]) for speed in (1.0, 2.0, 2.1)]
    assert ends == ["landed", "landed", "ballistic"]


def hop() -> tuple[np.ndarray, dict, list[FlightEvent]]:
    """A made-up flight in which every maximum is in a different place."""
    t = np.linspace(0.0, 10.0, 1001)
    z = 40.0 * np.sin(np.pi * t / 10) + 1.0
    data = {
        "altitude": z, "speed": 30.0 - np.abs(t - 2.0), "mach": 0.1 - 0.001 * np.abs(t - 2.0), "dynamic_pressure": 500.0 * np.exp(-((t - 2.5) / 1.0) ** 2),
        "acceleration": np.stack([np.where(t > 6, 90.0, 0.0), 0 * t, np.where(t < 3, 20.0, -9.0)], -1), "thrust": np.where(t < 3, 15.0, 0.0),
        "tilt": np.where(t <= 3, 0.1 * t, 2.0), "alpha": np.where(t < 0.9, 1.5, 0.05 * t), "stability": 1.0 + 0.1 * t,
        "position": np.stack([3 * t / 10, 4 * t / 10, z], -1),
    }
    events = [event("liftoff", 0.1), event("rail_exit", 0.5, speed=12.0), event("burnout", 3.0, z[300], 29.0), event("apogee", 5.0),
              event("deploy", 6.0, speed=26.0), event("landing", 10.0, 1.0, 22.0)]
    return t, data, events


def test_headline_numbers_look_at_the_right_part_of_the_flight():
    out = headline_numbers(*hop())
    assert set(out) == set(HEADLINES)
    expected = dict(
        apogee=41.0, apogee_time=5.0, max_speed=30.0, max_mach=0.1, max_dynamic_pressure=500.0,
        burnout_time=3.0, burnout_altitude=40 * math.sin(0.3 * math.pi) + 1,
        max_acceleration=20.0,      # the 92 m/s^2 come with the parachute
        max_tilt=0.3,               # only under thrust
        max_alpha=1.5,              # as it leaves the rail, slowly in the wind
        min_stability=1.05, max_stability=1.3, rail_exit_speed=12.0, deployment_speed=26.0, deployment_delay=1.0, landing_speed=22.0, flight_time=10.0,
        landing_east=3.0, landing_north=4.0, drift=5.0)
    for name, value in expected.items():
        assert out[name] == pytest.approx(value, abs=1e-9), name


def test_what_counts_begins_as_the_rocket_leaves_its_guide_and_ends_with_the_burnout():
    """Both instants included, also when the sample that was kept there is a rounding error late."""
    t, data, events = hop()
    t[300] += 1e-9
    data["stability"] = np.select([np.isclose(t, 0.5), np.isclose(t, 3.0), np.isclose(t, 0.49) | np.isclose(t, 3.01)], [1.1, 1.9, 0.0], 1.5)
    out = headline_numbers(t, data, events)
    assert (out["min_stability"], out["max_stability"]) == (1.1, 1.9)


def test_air_from_the_side_of_a_rocket_that_still_stands_is_no_angle_of_attack():
    """From a pad it leaves at no speed, and any wind comes from the side at first. That says nothing, but its margin counts."""
    t, data, events = hop()
    out = headline_numbers(t, data, [e for e in events if e.name != "rail_exit"])
    assert out["max_alpha"] == pytest.approx(0.15), "with a tenth of the highest dynamic pressure and more"
    assert out["min_stability"] == pytest.approx(1.01) and out["max_tilt"] == pytest.approx(0.3)


def test_what_did_not_happen_is_nan():
    t, data, _ = hop()
    out = headline_numbers(t, data, [event("no_liftoff")])
    assert all(math.isnan(out[k]) for k in ("max_tilt", "burnout_time", "rail_exit_speed", "deployment_delay", "landing_speed", "flight_time", "drift"))
    assert all(math.isnan(v) for v in headline_numbers(np.zeros(0), {}, []).values())


def test_derived_events():
    t, data, _ = hop()
    assert [(e.name, e.time) for e in derived_events(t, data)] == [("max_speed", 2.0), ("max_q", 2.5)], "tilting over after burnout is not a loss of control"
    data["tilt"] = np.where(t > 1.5, 2.0, 0.0)
    lost = derived_events(t, data)[-1]
    assert lost.name == "lost_control" and lost.time == pytest.approx(1.51)


def test_wilson_interval_has_its_nominal_coverage():
    assert wilson_interval(0, 20)[0] == 0.0 and wilson_interval(0, 20)[1] == pytest.approx(0.1611, abs=1e-4)
    for n, p in ((40, 0.5), (200, 0.97)):
        k = np.arange(n + 1)
        low, high = np.array([wilson_interval(int(i), n) for i in k]).T
        covered = stats.binom.pmf(k, n, p)[(low <= p) & (p <= high)].sum()
        assert covered == pytest.approx(0.95, abs=0.03)
        reference = stats.binomtest(int(n * p), n).proportion_ci(0.95, method="wilson")
        np.testing.assert_allclose(wilson_interval(int(n * p), n), [reference.low, reference.high], rtol=1e-12)


def test_landing_ellipse_of_a_normal_distribution():
    """Long axis of 30 m toward 60 degrees east of north, short one of 10 m."""
    rng, a = np.random.default_rng(0), math.radians(60)
    long, short = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)])
    points = np.array([100.0, -50.0]) + 30 * rng.normal(size=(40000, 1)) * long + 10 * rng.normal(size=(40000, 1)) * short
    out = landing_pattern(points)
    np.testing.assert_allclose(out["mean"], [100, -50], atol=0.5)
    for k, e in zip((1, 2, 3), out["ellipses"]):
        assert e["sigma"] == k
        np.testing.assert_allclose([e["semi_major"], e["semi_minor"], e["azimuth_deg"]], [30 * k, 10 * k, 60], rtol=0.02)
        u, v = (points - out["mean"]) @ long / e["semi_major"], (points - out["mean"]) @ short / e["semi_minor"]
        assert np.mean(u**2 + v**2 < 1) == pytest.approx(e["probability"], abs=0.01)
    inside = [np.mean(np.linalg.norm(points - out["mean"], axis=1) < r) for r in out["radii"].values()]
    np.testing.assert_allclose(inside, [0.5, 0.9, 0.95, 0.99], atol=1e-3)


def test_landing_radii_of_a_round_pattern():
    points = 20 * np.random.default_rng(1).normal(size=(40000, 2))
    assert landing_pattern(points)["radii"]["p50"] == pytest.approx(20 * math.sqrt(2 * math.log(2)), rel=0.02), "circular error probable"


def dispersed(n, seed=0, **columns):
    data = EpisodeParams.nominal(n, dtype=torch.float64).data.numpy().copy()
    for name, (low, high) in columns.items():
        s = param_slice(name)
        data[1:, s] = np.random.default_rng([seed, s.start]).uniform(low, high, (n - 1, s.stop - s.start))
    return data


def test_influences_are_spearman_correlations_sorted_by_strength():
    p = dispersed(300, thrust_scale=(0.9, 1.1), ca_scale=(0.9, 1.1), gyro_bias=(-1, 1), gust_seed=(0, 1))
    thrust, drag, gust = (p[:, param_slice(k)][:, 0] for k in ("thrust_scale", "ca_scale", "gust_seed"))
    apogee = np.exp(8 * thrust) - 8000 * drag + 1000 * gust
    apogee[5] = np.nan
    found = influences(p, {"apogee": apogee, "flat": np.ones(300)})
    assert list(found) == ["apogee"]
    assert [f["parameter"] for f in found["apogee"]] == ["thrust_scale", "ca_scale"], "neither the seed of the gusts nor the gyro may appear"
    ok = np.isfinite(apogee)
    for f, x in zip(found["apogee"], (thrust, drag)):
        assert f["component"] is None and f["correlation"] == pytest.approx(stats.spearmanr(x[ok], apogee[ok])[0], abs=1e-12)


def test_a_sideways_disturbance_counts_by_its_size():
    p = dispersed(400, thrust_misalign=(-0.01, 0.01))
    x, y = p[:, param_slice("thrust_misalign")].T
    found = influences(p, {"max_tilt": x**2 + y**2, "landing_east": -x})
    assert found["max_tilt"][0]["component"] == "magnitude" and found["max_tilt"][0]["correlation"] == pytest.approx(1.0)
    assert found["landing_east"][0]["component"] == 0 and found["landing_east"][0]["correlation"] == pytest.approx(-1.0)


def test_chance_is_not_reported_as_influence():
    everything = dispersed(100, **{k: (0.0, 1.0) for k in ("thrust_scale", "cg_offset", "ca_scale", "wind_offset", "gyro_bias", "accel_bias")})
    named = sum(bool(influences(everything, {"noise": np.random.default_rng(i).normal(size=100)})) for i in range(200))
    assert named < 20, "at 95 percent confidence, 10 batches of 200 are expected to name something"


def flight(n, landing=10.0, height=100.0):
    t = np.linspace(0.0, landing, 201)
    altitude = height * 4 * (t / landing) * (1 - t / landing)
    f = Flight(t, {"altitude": altitude}, [event("deploy"), event("landing", landing)], dict.fromkeys(HEADLINES, math.nan))
    f.summary.update(apogee=height, landing_east=float(n), landing_north=float(n % 3))
    return f


def test_rounding_errors_are_no_spread():
    """The burnout of a motor that nobody varies comes after sums of the same steps in another order."""
    p = dispersed(60, thrust_scale=(0.9, 1.1))
    burnouts = 3.4 + 1e-15 * np.argsort(p[:, param_slice("thrust_scale")][:, 0])
    assert len(set(burnouts)) > 1 and influences(p, {"burnout_time": burnouts}) == {}
    flights = [flight(n) for n in range(60)]
    for f, burnout in zip(flights, burnouts):
        f.summary["burnout_time"] = burnout
    clock = band_clock(flights)
    out = batch_statistics([summary_row(f) for f in flights], p, clock, np.array([altitude_history(f, clock) for f in flights]))
    assert out["numbers"]["burnout_time"]["std"] == 0.0 and out["numbers"]["landing_east"]["std"] > 0.0


def test_batch_statistics_from_flights():
    rng = np.random.default_rng(2)
    heights = np.concatenate([[100.0], rng.normal(100.0, 5.0, 399)])
    flights = [flight(n, 10.0 + 0.01 * n, h) for n, h in enumerate(heights)]
    flights[7] = Flight(np.zeros(0), {}, [event("failed")], dict.fromkeys(HEADLINES, math.nan))
    clock = band_clock(flights[:64])
    altitudes = np.array([altitude_history(f, clock) for f in flights])
    out = batch_statistics([summary_row(f) for f in flights], dispersed(400, thrust_scale=(0.9, 1.1)), clock, altitudes)
    assert out["count"] == 400 and out["outcomes"] == {"landed": 399, "failed": 1} and out["landed_rate"] == pytest.approx(399 / 400)
    assert out["landed_interval"] == wilson_interval(399, 400)
    known = np.delete(heights, 7)
    apogee = out["numbers"]["apogee"]
    np.testing.assert_allclose([apogee[k] for k in ("nominal", "mean", "std", "p5", "max", "count")],
                               [100.0, known.mean(), known.std(ddof=1), np.percentile(known, 5), known.max(), 399])
    assert "max_mach" not in out["numbers"] and len(out["landing"]["ellipses"]) == 3
    bands = out["altitude"]
    middle = int(np.argmax(bands["nominal"]))
    assert bands["p5"][middle] < bands["p50"][middle] < bands["p95"][middle]
    np.testing.assert_allclose(np.interp(5.0, bands["time"], bands["nominal"]), 100.0, atol=0.1)
    step = bands["time"][1]
    assert 13.99 <= bands["time"][-1] < 13.99 + step and bands["p95"][-1] == pytest.approx(0.0, abs=1e-9), "until the last one is down"


def test_nobody_lands_safely_in_flights_that_end_before():
    """They may still go wrong until then, and something may be to blame."""
    p = dispersed(40, thrust_scale=(0.9, 1.1))
    weak = p[:, param_slice("thrust_scale")][:, 0] < 0.93
    flights = [flight(n) for n in range(40)]
    for f, lost in zip(flights, weak):
        f.events = [event("apogee"), *([event("lost_control")] if lost else [])]
    clock = band_clock(flights)
    out = batch_statistics([summary_row(f) for f in flights], p, clock, np.array([altitude_history(f, clock) for f in flights]))
    assert out["outcomes"] == {"ended": 40 - weak.sum(), "lost_control": weak.sum()} and not {"landed_rate", "landed_interval"} & out.keys()
    assert out["influences"]["went_well"][0]["parameter"] == "thrust_scale" and out["influences"]["went_well"][0]["correlation"] > 0.5


def test_bands_leave_out_flights_that_are_over():
    """Against numpy's own percentiles of what is known, instant by instant."""
    clock, rng = np.arange(40.0), np.random.default_rng(2)
    altitudes = rng.normal(100.0, 10.0, (30, 40))
    altitudes[np.arange(40.0) > rng.integers(1, 60, (30, 1))] = np.nan
    altitudes[0] = np.nan                       # one that never flew
    bands = altitude_bands(clock, altitudes)
    for share in PERCENTILES:
        np.testing.assert_allclose(bands[f"p{share}"], np.nanpercentile(altitudes, share, axis=0), rtol=1e-12)


def test_a_flight_survives_its_file(tmp_path):
    """Channels that move, rest, are missing or empty all come back as they were, in single precision."""
    t = np.linspace(0.0, 3.0, 3001)
    data = {"position": np.sin(np.outer(t, [1.0, 2.0, 3.0])), "thrust": np.where(t < 1.0, 10.0 + t, 0.0), "nav_altitude": np.where(t < 1.0, t, np.nan)}
    for n in (3001, 1, 0):
        flight = Flight(t[:n], {k: v[:n] for k, v in data.items()}, [event("apogee", 1.5, 1.0, 2.0)], {"apogee": 1.0}, {"thrust_scale": 1.1}, ["one"])
        flight.save(tmp_path / f"{n}.npz")
        again = Flight.load(tmp_path / f"{n}.npz")
        assert (again.events, again.summary, again.parameters, again.warnings) == (flight.events, flight.summary, flight.parameters, flight.warnings)
        np.testing.assert_array_equal(again.time, flight.time)
        assert again.data.keys() == data.keys()
        for name, values in flight.data.items():
            np.testing.assert_array_equal(again.data[name], values.astype(np.float32))
    assert (tmp_path / "3001.npz").stat().st_size < 3001 * (8 + 4 * 3 + 4), "what rests takes little room"


def test_altitude_after_the_end_of_a_flight():
    landed, given_up = flight(0, 10.0), flight(1, 10.0)
    given_up.events = [event("timeout", 10.0)]
    clock = np.array([5.0, 10.0, 12.0])
    np.testing.assert_allclose(altitude_history(landed, clock), [100, 0, 0], atol=1e-9)
    np.testing.assert_array_equal(np.isnan(altitude_history(given_up, clock)), [False, False, True])
