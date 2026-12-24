"""Calibration with the flight simulator itself: flights whose parameters are known, and flights that took place."""

import math

import numpy as np
import pytest
from synthetic import ROOT, altimeter_csv, flight_computer_readings, fly, sd_log, simulator

from ember_sim.spec import CalibrationSpec, MissionSpec
from ember_sim.studio.configs import load_job
from ember_sim.sysid.calibrate import calibrate
from ember_sim.validation.dataset import DATA, load_dataset

pytestmark = pytest.mark.slow


def mission(name) -> MissionSpec:
    return load_job("flight", ROOT / "configs" / "missions" / f"{name}.yaml")


def test_a_finned_rocket_with_an_altimeter(tmp_path):
    """Sparrow with 5 percent more thrust and 15 percent more drag than its file says, in a wind that nobody told the calibration about."""
    drift = mission("sparrow-drift")
    truth = {"thrust_scale": 1.05, "ca_scale": 1.15}
    flight = fly(simulator("sparrow-drift"), {**truth, "wind_offset": [1.0, -1.0, 0.0]}, rate=50.0)
    path = altimeter_csv(tmp_path / "sparrow.csv", flight, np.random.default_rng(0), accelerometer=0.05)
    result = calibrate(CalibrationSpec(vehicle=drift.vehicle, environment=drift.environment, launch=drift.launch, log=str(path), parameters=list(truth)))
    for e in result.estimates:
        assert abs(e.value - truth[e.unknown.name]) < 3.0 * e.deviation and e.deviation < 0.05 * e.value
    top = result.apogee()
    assert abs(top["after"] / top["recorded"] - 1.0) < 0.005 < 0.03 < abs(top["before"] / top["recorded"] - 1.0)
    # A simulated rocket that is through earlier than the real one must not open its parachute while the two are still compared.
    draggy = np.zeros((1, len(result.experiment.unknowns)))
    draggy[0, 1] = 6.0
    early = result.experiment.fly(draggy)[0]
    assert early.event("apogee").time < result.experiment.horizon - 0.5 and early.event("deploy") is None
    assert result.experiment.whole_flights(draggy)[0].event("deploy") is not None


@pytest.mark.parametrize("seed", [1, 3, 8])
def test_nothing_is_called_different_that_is_not(tmp_path, seed):
    """Sparrow as in its file, but with mass, wind, lean and sensors off by as much as they usually are, and gusts. A joint test of all
    parameters was alarmed by each of these flights."""
    drift, rng = mission("sparrow-drift"), np.random.default_rng(seed)
    draw = rng.standard_normal
    other = {"dry_mass_scale": math.exp(0.0305 * draw()), "wind_offset": [3.0 * draw(), 3.0 * draw(), 0.0], "launch_tilt": [0.0175 * draw(), 0.0175 * draw()]}
    path = altimeter_csv(tmp_path / "sparrow.csv", fly(simulator("sparrow-drift"), other, rate=50.0), rng, accelerometer=0.05)
    result = calibrate(CalibrationSpec(vehicle=drift.vehicle, environment=drift.environment, launch=drift.launch, log=str(path), parameters=["thrust_scale", "ca_scale"]))
    assert all(e.interval[0] < 1.0 < e.interval[1] for e in result.estimates) and result.chance > 0.05


def test_the_nozzle_of_atlas_from_the_log_of_its_flight_computer(tmp_path):
    """A nozzle that is mounted half a degree askew and turns 15 percent further than commanded about one axis. Noisy sensors, the
    attitude filter of the firmware, a breeze and gusts are between that and the record."""
    hop = mission("atlas-hop")
    truth = {"gimbal_bias": [math.radians(0.5), math.radians(-0.3)], "gimbal_gain": [1.15, 0.95]}
    flight = fly(simulator("atlas-hop"), {**truth, "gust_seed": 0.37}, rate=200.0, stop="burnout", seed=5)
    path = tmp_path / "flight000.bin"
    path.write_bytes(sd_log(flight_computer_readings(flight, np.random.default_rng(5))))
    result = calibrate(CalibrationSpec(vehicle=hop.vehicle, environment=hop.environment, launch=hop.launch, log=str(path), parameters=["gimbal_bias", "gimbal_gain"]))
    for e, exact in zip(result.estimates, [*truth["gimbal_bias"], *truth["gimbal_gain"]]):
        assert abs(e.value - exact) < 3.0 * e.deviation, e.unknown.name
        assert e.deviation < (math.radians(0.2) if "bias" in e.unknown.name else 0.12), "and it is known well enough to be of use"
    assert result.apogee() is None and result.experiment.horizon == pytest.approx(3.2, abs=0.05), "after burnout nothing steers it"


def real_flight(key, **settings):
    case = next(c for c in load_dataset() if c.key == key)
    columns = {"time": "time (s)", "altitude": "altitude (m)", "specific_force.z": "vertical acceleration (m/s^2)"}
    return calibrate(CalibrationSpec(vehicle=case.vehicle, environment=case.environment, launch=case.launch, log=str(DATA / key / "record.csv"), columns=columns,
                                     parameters=["thrust_scale", "burn_time_scale", "ca_scale"], **settings))


@pytest.mark.parametrize("key, nominal", [("ndrt", 0.08), ("genesis", -0.04)])
def test_a_calibrated_simulation_repeats_the_flight(key, nominal):
    result = real_flight(key)
    top = result.apogee()
    assert top["before"] / top["recorded"] - 1.0 == pytest.approx(nominal, abs=0.02) and abs(top["after"] / top["recorded"] - 1.0) < 0.005
    before, after = (result.misfit(simulated, fitted=True) for simulated in (result.before, result.after))
    assert after["altitude"] < 0.35 * before["altitude"] and result.misfit(result.after, fitted=False) == {}


@pytest.mark.parametrize("key, impulse, drag", [("halcyon", 0.974, 0.69), ("hedy", 1.017, 0.81), ("lince", 1.096, 1.32), ("prometheus", 0.986, 0.83)])
def test_a_calibration_finds_what_the_accelerometer_says_by_itself(key, impulse, drag):
    """``impulse`` is its integral over the burn, from the README of the dataset, and ``drag`` its reading in the coast, from docs/validation.md,
    both as fractions of what the vehicle file has and good to some 4 percent."""
    found = {e.unknown.name: e for e in real_flight(key).estimates}
    for name, known in (("thrust_scale", impulse), ("ca_scale", drag)):
        assert abs(found[name].value - known) < 2.0 * math.hypot(found[name].deviation, 0.04), name


@pytest.mark.parametrize("key, until", [("ndrt", 6.5), ("genesis", 6.8)])
def test_the_first_seconds_foretell_the_apogee(key, until):
    """Fitted from liftoff to three seconds after burnout. What happens in the ten or twenty seconds after that is left to the simulation."""
    result = real_flight(key, window=(0.0, until))
    top = result.apogee()
    assert abs(top["expected"] - top["recorded"]) < abs(top["before"] - top["recorded"])
    assert top["low"] < top["recorded"] < top["high"] and top["high"] - top["low"] < 0.15 * top["recorded"]
