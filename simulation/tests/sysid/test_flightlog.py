"""From a file to signals that count from the pad: liftoff, zero points, instruments that repeat themselves."""

import math
from pathlib import Path

import numpy as np
import pytest

from ember_sim.core.constants import G0
from ember_sim.sysid.flightlog import Liftoff, Signal, apogee_time, climb_left, find_liftoff, noise_level, opening_time, read_log, standard_altitude, thin
from ember_sim.validation.dataset import altimeter_reading, load_case

ROCKETPY = Path("/home/user/rocketpy-team/rocketpy/data/rockets")


def climb(t, thrust=60.0, burn=2.0):
    """Height and specific force of a rocket that leaves at t = 0, in vacuum."""
    top = thrust - G0
    boost, coast = np.clip(t, 0.0, burn), np.maximum(t - burn, 0.0)
    height = 0.5 * top * boost**2 + top * burn * coast - 0.5 * G0 * coast**2
    return np.maximum(height, 0.0), np.where(t < 0, G0, np.where(t < burn, thrust, 0.0))


def table(path, **columns):
    path.write_text(",".join(columns) + "\n" + "\n".join(",".join(f"{v:.4f}" for v in row) for row in zip(*columns.values())) + "\n")
    return path


@pytest.mark.parametrize("rate, noise, bias", [(100.0, 0.3, 0.0), (20.0, 1.0, 500.0), (10.0, 0.0, 0.0)])
def test_liftoff_from_altitude(tmp_path, rate, noise, bias):
    rng, t = np.random.default_rng(0), np.arange(-3.0, 9.0, 1 / rate)
    height, _ = climb(t)
    log = read_log(table(tmp_path / "log.csv", **{"time (s)": t + 41.3, "altitude (m)": height + bias + noise * rng.standard_normal(len(t))}))
    assert abs(log.liftoff.time - 41.3) < 2.0 * log.liftoff.uncertainty and log.liftoff.uncertainty < 0.3
    assert log.signals["altitude"].value.max() == pytest.approx(height.max(), abs=1.0 + 3 * noise), "heights count from the pad"


@pytest.mark.parametrize("rest", [G0, 0.0])
def test_liftoff_from_an_accelerometer_with_or_without_gravity(tmp_path, rest):
    rng, t = np.random.default_rng(0), np.arange(-4.0, 9.0, 0.01)
    height, force = climb(t)
    force[(t > -3.2) & (t < -3.17)] += 80.0          # somebody knocks at the rocket
    log = read_log(table(tmp_path / "log.csv", time=t + 7.0, altitude=height + 0.5 * rng.standard_normal(len(t)),
                         acceleration=force - G0 + rest + 0.4 + 0.3 * rng.standard_normal(len(t))))
    assert log.liftoff.time == pytest.approx(7.0, abs=0.03) and "accelerometer" in log.liftoff.method
    force = log.signals["specific_force.z"]
    assert np.median(force.between(5.0, 6.9).value) == pytest.approx(G0, abs=0.1) and np.median(force.between(8.0, 8.9).value) == pytest.approx(60.0, abs=0.1)
    assert np.median(force.between(10.0, 12.0).value) == pytest.approx(0.0, abs=0.1)


@pytest.mark.parametrize("rest", [G0, 0.0])
def test_a_record_that_starts_in_the_air_tells_the_two_kinds_of_accelerometer_apart(tmp_path, rest):
    t = np.arange(0.1, 9.0, 0.02)
    height, force = climb(t)
    log = read_log(table(tmp_path / "log.csv", time=t, altitude=height, acceleration=force - G0 + rest))
    np.testing.assert_allclose(log.signals["specific_force.z"].value, force, atol=1e-3)


def test_an_accelerometer_in_the_wrong_unit_is_pointed_out(tmp_path):
    t = np.arange(-2.0, 9.0, 0.02)
    height, force = climb(t)
    log = read_log(table(tmp_path / "log.csv", time=t, altitude=height, acceleration=force / 0.3048), {"time": "time", "altitude": "altitude", "specific_force.z": "acceleration"})
    assert any(note.key == "rest" and "32.2 m/s^2" in note.text for note in log.notes)


def test_the_top_is_not_the_spike_of_the_ejection_charge(tmp_path):
    t = np.arange(-1.0, 20.0, 0.05)
    height, _ = climb(t)
    top = t[np.argmax(height)]
    height[(t > top + 2.0) & (t < top + 2.2)] += 900.0
    log = read_log(table(tmp_path / "log.csv", time=t, altitude=height))
    assert apogee_time(log.signals) == pytest.approx(top, abs=0.1) and log.liftoff.time == pytest.approx(0.0, abs=0.2)


@pytest.mark.parametrize("rate, noise", [(200.0, 0.5), (10.0, 0.3), (1.0, 0.0)])
@pytest.mark.parametrize("end", [4.0, 10.0, 12.23, 16.0])
def test_how_much_higher_the_rocket_climbs_after_the_end_of_the_record(rate, noise, end):
    """Without drag it is what the books say, and nothing for a record that goes on to the top or beyond."""
    t = np.arange(0.0, end + 1e-9, 1 / rate)
    height, _ = climb(t)
    left = climb(np.array([12.23]))[0][0] - height[-1] if t[-1] < 12.23 else 0.0
    found = climb_left({"altitude": Signal(t, height + noise * np.random.default_rng(0).standard_normal(len(t)), "a")})
    assert found == pytest.approx(left, rel=0.05, abs=0.05)
    assert climb_left({"load_factor": Signal(t, height, "f")}) == math.inf, "nobody knows without a height"


def test_a_record_that_falls_silent_on_the_ground_climbs_no_more():
    """Some write a last line long after the others."""
    t = np.append(np.arange(0.0, 24.0, 0.1), 60.0)
    assert climb_left({"altitude": Signal(t, climb(t)[0], "a")}) == 0.0


@pytest.mark.parametrize("name", ["specific_force.z", "acceleration.up"])
def test_a_pull_shortly_before_the_top_is_noticed(tmp_path, name):
    """And a motor that burns out, drag that fades, noise, and a pull while the rocket falls are not taken for one."""
    t = np.arange(-1.0, 15.0, 0.02)
    height, force = climb(t)
    top = t[np.argmax(height)]
    force = force + 0.3 * np.random.default_rng(0).standard_normal(len(t))
    columns = {"time": "time", "altitude": "altitude", name: "force"}
    seen = lambda pull: opening_time(read_log(table(tmp_path / "log.csv", time=t, altitude=height, force=force + pull - (G0 if name == "acceleration.up" else 0.0)), columns).signals)  # noqa: E731
    assert seen(0.0) == seen(-60.0 * (np.abs(t - top - 1.0) < 0.1)) == math.inf
    assert seen(-20.0 * (np.abs(t - top + 1.0) < 0.1)) == pytest.approx(top - 1.2, abs=0.13)


@pytest.mark.parametrize("name", ["specific_force.z", "load_factor", "acceleration.up"])
@pytest.mark.parametrize("dying", [0.05, 1.0])
def test_a_burnout_shortly_before_the_top_is_not_taken_for_a_pull(name, dying):
    """A light, thick rocket on a small motor coasts for two seconds and a half. What it feels passes through zero while the thrust
    gives way to the drag, by which it then slows down as in the books: ``v = u tan(g s / u)``, ``s`` seconds before the top."""
    burn, coast, fastest = 1.9, 2.5, 30.0       # s, s, and m/s at which it would fall
    t = np.arange(0.0, burn + coast + 1.0, 0.02)
    turn = G0 * np.clip(burn + coast - t, 0.0, coast) / fastest
    drag, speed = G0 * np.tan(turn) ** 2, fastest * np.tan(turn[0])
    push = speed / burn + G0
    height = np.where(t < burn, 0.5 * speed / burn * t**2, 0.5 * speed * burn + fastest**2 / G0 * np.log(np.cos(turn) / np.cos(turn[0])))
    force = np.interp(t, [burn - dying, burn], [push, -drag[0]]) * (t < burn) - drag * (t >= burn) + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    felt = {"specific_force.z": force, "load_factor": np.abs(force), "acceleration.up": force - G0}[name]
    assert opening_time({"altitude": Signal(t, height, "a"), name: Signal(t, felt, "f")}) == math.inf


def test_satellite_positions(tmp_path):
    t = np.arange(-2.0, 9.0, 0.1)
    height, _ = climb(t)
    east, north = 3.0 * np.maximum(t, 0.0), -5.0 * np.maximum(t, 0.0)
    # Lengths of an arc minute on the WGS84 ellipsoid at 47 degrees north.
    latitude, longitude = 47.0 + north / (60 * 1853.0), 9.0 + east / (60 * 1855.3 * 1.0018 * math.cos(math.radians(47.0)))
    fix = np.repeat(np.arange(0, len(t), 5), 5)[:len(t)]        # two fixes per second in a table with ten rows
    latitude[3:5] = longitude[3:5] = 0.0
    text = ["time,alt,latitude,longitude,sats"] + [f"{a:.2f},{400 + height[k]:.2f},{latitude[k]:.7f},{longitude[k]:.7f},9" for a, k in zip(t, fix)]
    path = tmp_path / "gps.csv"
    path.write_text("\n".join(text))
    log = read_log(path)
    assert set(log.signals) == {"position.up", "position.east", "position.north"}
    for name, truth in (("position.up", height), ("position.east", east), ("position.north", north)):
        s = log.signals[name].between(1.0, 8.0)
        assert 1.5 < s.rate < 2.5, "repeated fixes are not measurements"
        np.testing.assert_allclose(s.value, np.interp(s.time, t, truth), rtol=2e-3, atol=0.05)


def test_repeated_samples_are_dropped_but_not_those_of_a_coarse_converter(tmp_path):
    rng, t = np.random.default_rng(0), np.arange(-1.0, 8.0, 1e-3)
    height, force = climb(t)
    fresh = np.arange(len(t)) // 20 * 20        # a barometer with 50 Hz in a log with 1 kHz
    coarse = np.round((force + 0.4 * rng.standard_normal(len(t))) / 1.5) * 1.5
    log = read_log(table(tmp_path / "log.csv", time=t, altitude=(height + 0.3 * rng.standard_normal(len(t)))[fresh], acceleration=coarse))
    assert log.signals["altitude"].rate == pytest.approx(50.0, rel=0.05) and len(log.signals["specific_force.z"].time) == len(t)


def test_both_altimeter_formulas():
    """Commercial altimeters subtract two heights in the standard atmosphere, the Ember firmware takes the pad for sea level."""
    case = load_case("prometheus")                  # 1400 m above sea level, in warm air
    height = np.array([0.0, 1000.0, 3000.0])
    pressure = np.interp(height, [level.altitude - case.environment.site.elevation for level in case.environment.atmosphere.profile],
                         [level.pressure for level in case.environment.atmosphere.profile])
    np.testing.assert_allclose(standard_altitude(pressure, pressure[0], "standard"), altimeter_reading(case.environment, height), rtol=2e-3)
    firmware = 44330.0 * (1.0 - (pressure / pressure[0]) ** 0.1902949)
    np.testing.assert_allclose(standard_altitude(pressure, pressure[0], "pad"), firmware)
    assert firmware[1] > 1.02 * standard_altitude(pressure, pressure[0], "standard")[1], "the choice matters at such a height"


def test_noise_and_thinning():
    rng, t = np.random.default_rng(0), np.arange(0.0, 10.0, 0.01)
    signal = Signal(t, climb(t)[0] + 0.7 * rng.standard_normal(len(t)), "")
    assert noise_level(signal) == pytest.approx(0.7, rel=0.1)
    slow = thin(signal, 10.0)
    assert slow.rate == pytest.approx(10.0) and noise_level(slow) < 0.35
    np.testing.assert_allclose(slow.value, climb(slow.time)[0], atol=1.0)
    assert thin(slow, 10.0) is slow


def test_refusals(tmp_path):
    t = np.arange(0.0, 5.0, 0.1)
    path = table(tmp_path / "log.csv", time=t, altitude=0.01 * t)
    with pytest.raises(ValueError, match="no launch found"):
        read_log(path)
    assert read_log(path, liftoff=1.0).liftoff == Liftoff(1.0, 0.0, "as given")
    with pytest.raises(ValueError, match="'altitud' is not something a log can hold"):
        read_log(path, {"time": "time", "altitud": "altitude"})
    with pytest.raises(ValueError, match="which column of log.csv is the time"):
        read_log(path, {"altitude": "altitude"})
    with pytest.raises(ValueError, match="no column 'height'; it has 'time', 'altitude'"):
        read_log(path, {"time": "time", "altitude": "height"})


@pytest.mark.skipif(not ROCKETPY.is_dir(), reason="needs a checkout of RocketPy")
@pytest.mark.parametrize("file, by_hand", [
    # What somebody found who looked at the curves, see validation/data/extract.py.
    ("andromeda/flight_data.csv", -0.19), ("camoes/flight_data.csv", -0.10), ("polito/altimeter_cavour.csv", -0.08), ("genesis/flight_data_faraday.csv", -0.06),
    ("astg/altimeter_halcyon.csv", -0.17), ("hedy/cats_tust/filteredDataInfo.csv", -0.05), ("lince/main_data.csv", -0.08), ("valkyrie/flightInfo_merged.csv", -0.08),
    ("NDRT_2020/ndrt_2020_flight_data.csv", 0.13), ("prometheus/2022-06-24-serial-5115-flight-0001-TeleMetrum.csv", -0.03),
])
def test_liftoff_in_real_logs(file, by_hand):
    log = read_log(ROCKETPY / file)
    assert abs(log.liftoff.time - by_hand) < max(0.08, 1.5 * log.liftoff.uncertainty)


def test_liftoff_needs_a_push_or_a_climb():
    t = np.arange(0.0, 5.0, 0.01)
    with pytest.raises(ValueError, match="no launch found"):
        find_liftoff({"specific_force.z": Signal(t, np.full(len(t), G0), "")})
