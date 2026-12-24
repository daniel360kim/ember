"""From a log to calibrated parameters and everything that is said about them.

The rocket is a point mass (point_mass.py), so that the truth is known and a calibration takes a second. The slow
tests at the end use the simulator and real flights.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from point_mass import PointMass
from synthetic import altimeter_csv

from ember_sim import jobs
from ember_sim.core.params import PARAMS, EpisodeParams
from ember_sim.runs import RunStore
from ember_sim.sim.dispersion import sample_dispersions
from ember_sim.sim.result import Flight
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import CalibrationSpec, MissionSpec, SimulationSpec, VehicleSpec
from ember_sim.spec.vehicle import ThrustCurve
from ember_sim.sysid.calibrate import _chance, _remarks, calibrate
from ember_sim.sysid.experiment import Experiment
from ember_sim.sysid.unknowns import episode_unknowns, given_unknowns

USUAL = {p.name: p.spread for p in PARAMS}
#: A measured temperature, which makes heights by barometer good to one percent instead of four.
WEATHER = {"atmosphere": {"model": "offset", "ground_temperature": 288.15, "ground_pressure": 101325.0}}


@pytest.fixture(scope="module")
def sparrow():
    from synthetic import ROOT

    spec = VehicleSpec.from_yaml(ROOT / "configs" / "vehicles" / "sparrow.yaml")
    return spec, compile_vehicle(spec)


@pytest.fixture
def rocket(monkeypatch, sparrow):
    """Puts a point mass in the place of the simulator. Returns a function that records a flight of another one."""
    def use(tmp_path, truth, *, simulated=PointMass(), real=None, seed=0, **instrument):
        monkeypatch.setattr(Experiment, "_build", lambda self, environment, base_dir: (sparrow[1], simulated))
        monkeypatch.setattr("ember_sim.sysid.experiment._INTERVALS", 50)        # not quite as many as usual, for speed
        flight = (real or PointMass(simulated.wind, simulated.lean)).fly(EpisodeParams.nominal(1, dtype=torch.float64).replace(**truth))[0]
        path = altimeter_csv(tmp_path / "flight.csv", flight, np.random.default_rng(seed), **instrument)
        return lambda parameters, **kw: CalibrationSpec(**{"vehicle": sparrow[0], "log": str(path), "parameters": parameters, **kw})

    return use


def by_name(result):
    return {e.unknown.name: e for e in result.estimates + result.instruments}


def off(estimate, truth):
    """Error in standard deviations."""
    return abs(estimate.value - truth) / estimate.deviation


def test_a_flight_with_known_parameters(rocket, tmp_path):
    truth = {"thrust_scale": 1.07, "ca_scale": 0.85}
    result = calibrate(rocket(tmp_path, truth, accelerometer=0.05, lag=0.12)(["thrust_scale", "ca_scale"]))
    found = by_name(result)
    assert result.fit.converged and result.fit.iterations < 15
    assert all(off(found[name], value) < 3.0 for name, value in truth.items())
    assert 0.025 < found["thrust_scale"].deviation < 0.04 and found["ca_scale"].deviation < 0.08, "nobody has weighed the rocket, so its mass is in doubt by 3 percent"
    assert found["thrust_scale"].learned > 0.5 and found["thrust_scale"].interval[0] < found["thrust_scale"].value < found["thrust_scale"].interval[1]
    assert found["barometer lag"].value == pytest.approx(0.12, abs=0.05), "the barometer trails, the accelerometer does not"
    before, after = (result.misfit(simulated, fitted=True) for simulated in (result.before, result.after))
    assert before["altitude"] > 20.0 and after["altitude"] < 1.0 and after["specific_force.z"] < 0.5 * before["specific_force.z"]
    top = result.apogee()
    assert abs(top["after"] - top["recorded"]) < 1.5 < 20.0 < abs(top["before"] - top["recorded"])
    assert "low" not in top, "what the instrument has shown there is no question"
    short = calibrate(rocket(tmp_path, truth)(["thrust_scale", "ca_scale"], window=(0.0, 3.0))).apogee()
    assert short["recorded"] == pytest.approx(top["recorded"], abs=2.0), "the window says what is fitted, not what is compared"
    assert short["low"] < short["expected"] < short["high"], "and the rest is foretold"


def test_how_high_the_rocket_was_is_not_what_the_altimeter_shows(rocket, tmp_path):
    """On a warm day it shows too little, here 4 percent. The accelerometer knows better."""
    class Warm(PointMass):
        def fly(self, ep):
            flight, = super().fly(ep)
            flight.data["pressure"] = 101325.0 * (1.0 - 0.96 * flight.data["altitude"] / 44330.8) ** 5.2559
            self.top = flight.summary["apogee"]
            return [flight]

    real = Warm()
    top = calibrate(rocket(tmp_path, {"thrust_scale": 1.05}, real=real, accelerometer=0.02)(["thrust_scale"])).apogee()
    assert top["recorded"] == pytest.approx(0.96 * real.top, rel=0.01) and top["after"] == pytest.approx(top["recorded"], rel=0.01)
    assert top["flown"] == pytest.approx(real.top, rel=0.015)


@pytest.mark.parametrize("noise", [0.0, 0.5])
@pytest.mark.parametrize("before, seen", [(0.7, False), (0.0, True), (-1.5, True)])
def test_a_record_shows_the_apogee_only_if_the_rocket_gets_there(rocket, tmp_path, before, seen, noise):
    """One that ends on the way up has a highest sample, too, at its end or, with noise, shortly before that."""
    real = PointMass()
    whole = real.fly(EpisodeParams.nominal(1, dtype=torch.float64))[0]
    real.settings = SimulationSpec(t_max=whole.summary["apogee_time"] - before)
    top = calibrate(rocket(tmp_path, {}, real=real, noise=noise)(["thrust_scale"])).apogee()
    assert (top is not None) == seen and (not seen or top["recorded"] == pytest.approx(whole.summary["apogee"], abs=2.0))


def test_a_parachute_that_opens_early_ends_the_comparison(rocket, tmp_path):
    """It stops the rocket 1.2 s before the top, which neither drag nor thrust would do. Until then the simulation follows the record."""
    truth = {"thrust_scale": 1.07, "ca_scale": 0.85}

    class Early(PointMass):
        def fly(self, ep):
            flight, = super().fly(ep)
            data, opens = flight.data, flight.summary["apogee_time"] - 1.2
            after, pulling = flight.time > opens, (flight.time > opens) & (flight.time < opens + 0.25)
            data["pressure"][after] = np.interp(opens, flight.time, data["pressure"])
            data["acceleration"][pulling, 2] -= 40.0
            self.opens = opens
            return [flight]

    real = Early()
    result = calibrate(rocket(tmp_path, truth, real=real, accelerometer=0.05)(["thrust_scale", "ca_scale"]))
    assert real.opens - 0.5 < result.experiment.horizon < real.opens and all(off(by_name(result)[name], value) < 3.0 for name, value in truth.items())
    assert "parachute" in [note.key for note in result.notes] and result.misfit(result.after, fitted=True)["altitude"] < 1.0


def test_what_is_given_is_in_doubt_unless_it_was_measured(rocket, tmp_path, sparrow, monkeypatch):
    """Mass, wind and rail stay at their usual values, or are estimated if somebody asks for them."""
    ask = rocket(tmp_path, {"thrust_scale": 1.07}, accelerometer=0.05)
    given = lambda result: {u.name: u.spread for u in result.experiment.given}  # noqa: E731
    guessed = calibrate(ask(["thrust_scale", "ca_scale"]))
    assert given(guessed) == {"dry_mass_scale": pytest.approx(0.0305, abs=1e-3), "wind_offset.east": 3.0, "wind_offset.north": 3.0, "launch_tilt.x": 0.0175, "launch_tilt.y": 0.0175}
    assert [g["name"] for g in guessed.report()["given"]] == list(given(guessed)) and (guessed.fit.z[-5:] == 0.0).all()
    assert "launch_tilt.y" not in [u.name for u in given_unknowns(episode_unknowns(["launch_tilt"], USUAL), USUAL, weighed=False, weather_known=True)]

    document = sparrow[0].model_dump(mode="json", by_alias=True)
    document["stages"][0]["measured"] = {"mass": 0.1, "cg": [0, 0, 0.3]}
    monkeypatch.setattr(sparrow[1], "spec", VehicleSpec.model_validate(document))
    weighed = calibrate(ask(["thrust_scale", "ca_scale"]))
    assert given(weighed)["dry_mass_scale"] == 0.01 and weighed.estimates[0].deviation < 0.7 * guessed.estimates[0].deviation


def test_the_rest_of_the_record_is_a_test(rocket, tmp_path):
    spec = rocket(tmp_path, {"thrust_scale": 0.94, "ca_scale": 1.12}, accelerometer=0.03)(["thrust_scale", "ca_scale"], window=(0.0, 3.5))
    result = calibrate(spec)
    assert result.experiment.window == (0.0, 3.5) and result.experiment.horizon > 5.0
    before, after = (result.misfit(simulated, fitted=False)["altitude"] for simulated in (result.before, result.after))
    assert after < 0.2 * before
    recorded = result.experiment.record[~result.experiment.fitted]
    low, high = np.percentile(result.possible[:, ~result.experiment.fitted], [5, 95], axis=0)
    assert np.mean((recorded > low - 2.0) & (recorded < high + 2.0)) > 0.8, "what is still possible includes what happened, up to the noise"


def test_what_cannot_be_told_apart_is_named(rocket, tmp_path):
    spec = rocket(tmp_path, {"ca_scale": 1.1})(["thrust_scale", "ca_scale", "density_scale", "ignition_delay"])
    result = calibrate(spec)
    groups = {tuple(g["names"]): g["text"] for g in result.inseparable}
    assert "a combination" in groups["ca_scale", "density_scale"] and "next to nothing" in groups[("ignition_delay",)]
    assert not any("thrust_scale" in names for names in groups)
    correlations = np.array(result.report()["correlations"])
    assert correlations[1, 2] < -0.6 and np.allclose(np.diag(correlations), 1.0)
    assert by_name(result)["ignition_delay"].learned < 0.1


def test_a_direction_that_the_altitude_does_not_show(rocket, tmp_path):
    result = calibrate(rocket(tmp_path, {"launch_tilt": [0.13, 0.0]}, noise=0.1)(["launch_tilt.x"], prior_strength=0.01, environment=WEATHER))
    assert abs(by_name(result)["launch_tilt.x"].value) == pytest.approx(0.13, abs=0.04)
    assert any(note.key == "opposite" and "launch_tilt.x" in note.text for note in result.notes)


def test_a_thrust_curve_of_another_shape_widens_the_uncertainty(rocket, tmp_path):
    ask = lambda real: calibrate(rocket(tmp_path, {"thrust_scale": 1.03}, real=real, accelerometer=0.03)(["thrust_scale", "ca_scale"]))  # noqa: E731
    right, wrong = ask(None), ask(PointMass(curve=0.4))
    assert wrong.fit.errors.settings["force"][0] > 3.0 * right.fit.errors.settings["force"][0]
    assert by_name(wrong)["thrust_scale"].deviation > 1.2 * by_name(right)["thrust_scale"].deviation, "on top of the doubt about the mass"


def test_a_strong_prior_keeps_the_usual_values(rocket, tmp_path):
    ask, gusty = rocket(tmp_path, {"thrust_scale": 1.07}), {"turbulence": {"model": "dryden", "sigma": 1.0}}
    free, held = (calibrate(ask(["thrust_scale"], prior_strength=s, environment=gusty)) for s in (0.0, 1e6))
    assert by_name(free)["thrust_scale"].value == pytest.approx(1.07, abs=0.02) and by_name(held)["thrust_scale"].value == pytest.approx(1.0, abs=1e-3)
    assert "turbulence" in [note.key for note in free.notes]


def test_how_likely_a_height_is():
    """Five percent more than expected is nothing for a rocket that the days make differ by four, and a lot for one that they make differ by one."""
    record = np.array([0.0, 50.0, 105.0, 7.0])
    experiment = SimpleNamespace(record=record, sampled=[SimpleNamespace(name="altitude", value=record[:3]), SimpleNamespace(name="speed", value=record[3:])])
    days = lambda spread: np.outer(1.0 + spread * np.linspace(-3**0.5, 3**0.5, 50), [0.0, 60.0, 100.0, 9.0])  # noqa: E731
    assert _chance(experiment, days(0.04)) == pytest.approx(0.22, abs=0.02) and _chance(experiment, days(0.01)) < 1e-3
    failed = days(0.04)
    failed[::2] = np.nan
    assert _chance(experiment, failed) > 0.1 and _chance(experiment, np.full((50, 4), np.nan)) is None
    experiment.sampled.pop(0)
    assert _chance(experiment, days(0.04)) is None, "nothing in the record shows the height"


def test_forces_that_nothing_explains(rocket, tmp_path):
    """An altimeter is a poor witness of a climb, so it is the first suspect, unless an accelerometer says the same."""
    def notes(**instrument):
        result = calibrate(rocket(tmp_path, {}, **instrument)(["thrust_scale"]))
        result.fit.errors = SimpleNamespace(settings={"force": (0.4, 1.0), "force east": (0.5, 3.0)})
        return {note.key: note.text for note in _remarks(result)}

    alone, both = notes(), notes(accelerometer=0.05)
    assert "Altimeters misread" in alone["contradiction"] and "Altimeters" not in both["contradiction"] and "40%" in both["contradiction"]
    assert "lose the satellites" in alone["position"]


def test_unlikely_values_are_pointed_out(rocket, tmp_path):
    result = calibrate(rocket(tmp_path, {"thrust_scale": 1.35})(["thrust_scale"]))
    assert [note.text.split()[0] for note in result.notes if note.key == "unusual"] == ["thrust_scale"]


def test_the_job_leaves_its_results_in_the_run(rocket, tmp_path):
    spec = rocket(tmp_path, {"thrust_scale": 1.05, "wind_offset": [2.0, 0.0, 0.0]})(["thrust_scale", "wind_offset.east"], environment=WEATHER)
    run = jobs.create_job(RunStore(tmp_path / "runs"), "calibrate", spec)
    summary = jobs.execute(run)
    assert run.info["status"] == "done" and summary["parameters"]["thrust_scale"]["value"] == pytest.approx(1.05, abs=0.03)
    assert summary["misfit"]["altitude"]["after"] < summary["misfit"]["altitude"]["before"]
    assert [row["unit"] for row in (*summary["parameters"].values(), *summary["misfit"].values())] == ["x", "m/s", "m"]

    written = {file.name: file.stat().st_mtime_ns for file in (run.path / "artifacts").rglob("*.*")}
    assert written["calibration.json"] == max(written.values()), "the Studio takes it for the sign that all is there"
    report = json.loads((run.path / "artifacts" / "calibration.json").read_text())
    assert [p["name"] for p in report["parameters"]] == ["thrust_scale", "wind_offset.east"] and [p["of_the_day"] for p in report["parameters"]] == [False, True]
    channel, = report["channels"]
    n = len(channel["time"])
    assert channel["name"] == "altitude" and all(len(channel[k]) == n for k in ("recorded", "before", "after", "low", "high", "weight"))
    assert channel["misfit"]["fitted"].keys() == {"before", "after"} and report["apogee"]["recorded"] > 100.0 and 0.0 < report["chance"] <= 1.0
    assert report["apogee"].keys() == {"recorded", "before", "after", "flown"} and summary["apogee"] == report["apogee"]

    dispersions = yaml.safe_load((run.path / "artifacts" / "dispersions.yaml").read_text())
    mission = MissionSpec(vehicle="sparrow", flights=3, dispersions=dispersions)
    ep = sample_dispersions(mission.dispersions, 3)
    assert (ep.thrust_scale == pytest.approx(summary["parameters"]["thrust_scale"]["value"], rel=1e-5)) and (ep.wind_offset[:, 1:] == 0.0).all()

    before, after = (VehicleSpec.model_validate(v) for v in (run.config["vehicle"], yaml.safe_load((run.path / "artifacts" / "vehicle.yaml").read_text())))
    change, = report["vehicle"]
    assert (change["path"], change["parameters"]) == ("stages.0.motors.0.motor", ["thrust_scale"]), "there is no place for the wind"
    assert after.name == f"{before.name} (calibration)" and after.stages[0].motors[0].motor == ThrustCurve.model_validate(change["value"])
    assert after.stages[0].parts == before.stages[0].parts

    metrics = run.metrics()
    assert metrics[-1]["rms_altitude"] < metrics[0]["rms_altitude"] and metrics[0].keys() >= {"iteration", "cost", "thrust_scale", "wind_offset.east"}
    flights = json.loads((run.path / "artifacts" / "flights.json").read_text())
    assert flights["saved"] == [0, 1] and flights["flights"][1]["apogee"] > flights["flights"][0]["apogee"]
    assert Flight.load(run.path / "artifacts" / "flights" / "1.npz").event("apogee")


def test_a_stopped_job_says_what_it_knows(rocket, tmp_path, monkeypatch):
    run = jobs.create_job(RunStore(tmp_path / "runs"), "calibrate", rocket(tmp_path, {"thrust_scale": 1.05})(["thrust_scale"]))
    monkeypatch.setattr(type(run), "should_stop", lambda self: True)
    summary = jobs.execute(run)
    assert run.info["status"] == "stopped" and len(run.metrics()) == 1 and "thrust_scale" in summary["parameters"]


@pytest.mark.parametrize("change, message", [
    ({"parameters": ["thrust"]}, "unknown episode parameter 'thrust'"),
    ({"parameters": ["gust_seed"]}, "cannot be estimated: gusts are drawn at random"),
    ({"parameters": ["accel_bias"]}, "Lag and scale of the instruments"),
    ({"parameters": ["wind_offset.x"]}, "'wind_offset' has the components east, north, up, not 'x'"),
    ({"parameters": ["thrust_scale.x"]}, "'thrust_scale' has no components"),
    ({"parameters": ["thrust_scale"], "window": (30.0, 40.0)}, "choose another one"),
    ({"parameters": ["thrust_scale"], "columns": {"time": "Time (s)", "latitude": "Altitude (ft)"}}, "no launch found"),
])
def test_refusals_say_what_to_do(rocket, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        calibrate(rocket(tmp_path, {})(**change))


def test_scales_of_parameters():
    """The spread for randomization counts as one standard deviation; factors are as often halved as doubled."""
    thrust, lag, delay, east = (episode_unknowns([name], USUAL)[0] for name in ("thrust_scale", "gimbal_tau_scale", "ignition_delay", "wind_offset.east"))
    assert thrust.value(1.0) == pytest.approx(1 / 0.95, rel=1e-3) and thrust.value(-1.0) == pytest.approx(0.95, rel=1e-3)
    assert lag.value(1.0) * lag.value(-1.0) == pytest.approx(1.0) and east.value(2.0) == 6.0 and east.component == 0
    assert delay.bounds[0] == 0.0 and delay.value(1.0) == pytest.approx(0.1), "a delay cannot be negative"
    assert [u.name for u in episode_unknowns(["gimbal_bias", "gimbal_bias.y"], USUAL)] == ["gimbal_bias.x", "gimbal_bias.y"]
