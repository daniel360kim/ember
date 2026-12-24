"""Design studies: what may change, what is measured, and what comes out.

Most tests put a formula in the place of the flights, so that the best design is known in closed form. The slow ones at
the end fly, and compare the result with that of trying every design on a grid.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ember_sim import jobs
from ember_sim.optimize.design import Bench, Study, Variable, optimize
from ember_sim.runs import RunStore
from ember_sim.sim.mission import run_mission
from ember_sim.sim.result import Flight, FlightEvent
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import MissionSpec, OptimizationSpec, VehicleSpec
from ember_sim.studio.analysis import Design as DesignPage

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SPAN, SWEEP, TUBE = "stages.0.parts.0.span", "stages.0.parts.0.sweep", "stages.0.body.1.length"


@pytest.fixture(scope="module")
def sparrow():
    return VehicleSpec.from_yaml(CONFIGS / "vehicles" / "sparrow.yaml")


def study_of(vehicle, variables, **settings):
    """``variables`` maps paths to bounds."""
    return OptimizationSpec(vehicle=vehicle, variables=[{"path": p, "low": low, "high": high} for p, (low, high) in variables.items()], **settings)


# --- what may change ------------------------------------------------------------------------


def test_variables_know_what_they_are(sparrow):
    span, count, pivot = (Variable.of(v, a) for v, a in zip(
        (sparrow, sparrow, VehicleSpec.from_yaml(CONFIGS / "vehicles" / "atlas.yaml")),
        study_of(sparrow, {SPAN: (0.03, 0.1), "stages.0.parts.0.count": (2.5, 6), "stages.0.motors.0.gimbal.pivot": (0.02, 0.09)}).variables))
    assert (span.label, span.unit, span.display_unit, span.now, span.whole) == ("fins span", "m", "mm", 0.06, False)
    assert (count.low, count.high, count.whole) == (3, 6, True) and count.value(0.5) in (4, 5) and isinstance(count.value(0.5), int)
    assert pivot.label == "main gimbal pivot"
    assert span.value(0.123456789) == 0.038642 and span.value(span.place(0.06)) == 0.06 and span.shown(0.0612) == "61.2 mm"


@pytest.mark.parametrize("path, bounds, message", [
    ("stages.0.parts.0.width", (0, 1), "stages.0.parts.0 has no 'width', only"),
    ("stages.0.parts.9.span", (0, 1), "stages.0.parts holds 0 fins, 1 launch lug"),
    ("stages.0.parts.0.span.x", (0, 1), "stages.0.parts.0.span is a single value"),
    ("stages.0.parts.0.section", (0, 1), "it is no number"),
    ("stages.0.parts.0.mass_override", (0, 1), "it is blank; give it a value first"),
    (SPAN, (0.1, 0.1), "there is nothing to choose from"),
    ("stages.0.parts.0.count", (3.2, 3.8), "there is nothing to choose from"),
])
def test_paths_that_lead_nowhere(sparrow, path, bounds, message):
    with pytest.raises(ValueError, match=message):
        Bench(study_of(sparrow, {path: bounds}))


@pytest.mark.parametrize("settings, message", [
    ({"objective": "target_apogee"}, "needs a 'target'"),
    ({"constraints": [{"metric": "mass"}]}, "the constraint on mass has neither 'low' nor 'high'"),
])
def test_incomplete_questions(sparrow, settings, message):
    with pytest.raises(ValueError, match=message):
        Study(study_of(sparrow, {SPAN: (0.03, 0.1)}, **settings))


# --- what is measured -----------------------------------------------------------------------


def test_numbers_without_a_flight_are_those_of_the_design_page(sparrow):
    bench = Bench(study_of(sparrow, {SPAN: (0.03, 0.1)}, objective="minimize_mass", constraints=[{"metric": "thrust_to_weight", "low": 5.0}, {"metric": "length", "high": 1.0}]))
    metrics, problem = bench.measure([0.08])
    page = DesignPage(bench.vehicle([0.08]), CONFIGS / "vehicles").analysis()
    assert problem == "" and metrics == pytest.approx({"mass": page["mass"]["total"], "length": page["length"], "thrust_to_weight": page["thrust_to_weight"]}, rel=1e-12)
    assert metrics["mass"] > bench.measure([0.06])[0]["mass"]


def test_what_does_not_fit_together_is_out_of_the_question(sparrow):
    bench = Bench(study_of(sparrow, {TUBE: (0.05, 0.5)}, objective="minimize_mass"))
    assert bench.measure([0.4])[1] == ""
    metrics, problem = bench.measure([0.08])
    assert metrics == {} and "'fins': the root chord (90.0 mm) is longer than 'tube' (80.0 mm)" in problem
    bench = Bench(study_of(sparrow, {"stages.0.parts.0.root_chord": (-0.1, 0.1)}, objective="minimize_mass"))
    assert "root_chord" in bench.measure([-0.05])[1]


def test_what_is_inside_has_to_stay_inside():
    """The wiring of Atlas is 600 mm long and lies in the middle of a tube of 800 mm. In a design it may not even stick out by as
    much as a motor tube may in a drawing."""
    bench = Bench(study_of(VehicleSpec.from_yaml(CONFIGS / "vehicles" / "atlas.yaml"), {TUBE: (0.2, 0.9)}, objective="minimize_mass"))
    assert [bench.measure([length])[1] for length in (0.6, 0.58, 0.5, 0.4)] == [
        "", "'wiring and adhesive': reaches 10.0 mm past the tail", "'wiring and adhesive': reaches 50.0 mm past the tail",
        "'wiring and adhesive': is longer (600.0 mm) than the whole airframe (550.0 mm)"]


@pytest.mark.parametrize("lean, limit", [
    (lambda wind: 30.0 * 5.0 / np.maximum(12.3 - wind, 0.8), 7.3),              # degrees; more and more until the rocket lies on its side
    (lambda wind: np.where(wind < 9.876, 10.0, 170.0), 9.876),                  # over at once
    (lambda wind: 0.5 * wind, 30.0), (lambda wind: 60.0 * wind, 0.5),           # beyond the strongest and below the weakest wind that is tried
])
def test_the_strongest_wind_it_withstands(sparrow, monkeypatch, lean, limit):
    """By formula. 30 degrees are allowed."""
    class Simulator:
        def fly(self, ep):
            return [Flight(np.zeros(1), {}, [], {"max_tilt": np.radians(tilt)}) for tilt in lean(ep.wind_scale[:, 0].numpy())]

    bench = Bench(study_of(sparrow, {SPAN: (0.03, 0.1)}, objective="maximize_wind", environment={"wind": {"model": "constant", "speed": 4.0, "from_deg": 90.0}, "turbulence": {"model": "dryden"}}))
    monkeypatch.setattr(bench, "_simulator", lambda vehicle, stop: Simulator())
    assert bench.wind_limit(bench.built(sparrow)) == pytest.approx(limit, abs=0.02)
    assert (bench.storm.wind.speed, bench.storm.wind.from_deg, bench.storm.turbulence.model) == (1.0, pytest.approx(90.0), "none")


def test_how_near_the_nozzle_comes_to_its_stops(monkeypatch):
    """Stops hold the servos. How far the thrust leans is something else for a linkage that is off."""
    atlas = VehicleSpec.from_yaml(CONFIGS / "vehicles" / "atlas.yaml")
    gimbal = atlas.stages[0].motors[0].gimbal
    gimbal.zero_deg, gimbal.travel = (1.0, -0.5), (0.8, 1.25)
    servos = np.array([[0.0, 0.0], [2.5, -4.0], [-3.0, 1.0]])       # degrees, of 5
    lean = Flight(np.arange(3.0), {"gimbal": np.radians(servos * gimbal.travel + gimbal.zero_deg)}, [], {"apogee": 100.0})
    bench = Bench(study_of(atlas, {TUBE: (0.7, 0.9)}))
    monkeypatch.setattr(bench, "fly", lambda vehicle, stop: lean)
    assert bench.measure([0.8])[0]["nozzle_use"] == pytest.approx(0.8)


def test_what_a_study_cannot_see_is_said(sparrow):
    document = sparrow.model_dump(mode="json", by_alias=True)
    document["stages"][0]["measured"] = {"mass": 0.1, "cg": [0, 0, 0.3]}
    notes = Bench(study_of(VehicleSpec.model_validate(document), {SPAN: (0.03, 0.1)}, objective="minimize_mass")).remarks()
    assert [note.key for note in notes] == ["fixed"] and "the mass of 'sustainer' is the measured one" in notes[0].text
    atlas, battery = VehicleSpec.from_yaml(CONFIGS / "vehicles" / "atlas.yaml"), "stages.0.parts.4.placement.offset"
    assert [[note.key for note in Bench(study_of(atlas, {path: bounds})).remarks()] for path, bounds in ((TUBE, (0.7, 0.9)), (battery, (-0.4, -0.3)))] == [
        ["autopilot"], ["autopilot", "collisions"]]


# --- what comes out -------------------------------------------------------------------------


def test_the_lightest_rocket_by_hand(sparrow):
    """Mass grows with the wall and the length of the tube, so the length ends at its limit and the wall at the edge of its range."""
    wall = "stages.0.body.1.wall_thickness"
    study = optimize(study_of(sparrow, {TUBE: (0.3, 0.6), wall: (0.0004, 0.001)}, objective="minimize_mass", constraints=[{"metric": "length", "low": 0.55}], population=6, iterations=8))
    length, thickness = study.best.values
    nose = sparrow.stages[0].body[0].length
    assert length == pytest.approx(0.55 - nose, abs=2e-4) and thickness == pytest.approx(0.0004, abs=2e-6) and study.usable(study.best)
    assert study.vehicle.stages[0].body[1].length == length and study.vehicle.name == "Sparrow (design study)"
    # One metre more of tube weighs the area of the wall times the density of cardboard.
    diameter, density = sparrow.stages[0].body[1].diameter, 680.0
    gram_per_metre = np.pi * (diameter - thickness) * thickness * density
    assert study.slopes["mass"][0] == pytest.approx(gram_per_metre, rel=0.02) and study.prices()[0] == pytest.approx(gram_per_metre, rel=0.02)
    assert any(note.key == "edge" and "tube wall thickness ended at the lower end of its range, 0.4 mm" in note.text for note in study.notes())


@pytest.fixture
def formula(monkeypatch):
    """Flights by formula: every metre of span costs 4 km of apogee, and fins make the rocket stable by their size and sweep."""
    def measure(self, values):
        span, sweep = values
        if span > 0.09:
            return {}, f"fins of {1e3 * span:.0f} mm break"
        return {"apogee": 700.0 - 4000.0 * span, "min_stability": 0.2 + 20.0 * span + 10.0 * sweep + 30.0 * span * sweep, "mass": 0.2 + span}, ""

    monkeypatch.setattr(Bench, "measure", measure)
    time = np.linspace(0.0, 1.0, 5)
    flight = Flight(time, {"altitude": 100 * time}, [FlightEvent("landing", 1.0, 0.0, 5.0)], {"apogee": 100.0})
    monkeypatch.setattr(Bench, "fly", lambda self, vehicle, stop: flight)


#: Sweep costs nothing, so it ends at 0.05. The span follows from 1.5 = 0.2 + 20 s + 10 * 0.05 + 30 * 0.05 s.
BOUNDS, STABLE, BEST_SPAN = {SPAN: (0.02, 0.10), SWEEP: (0.0, 0.05)}, [{"metric": "min_stability", "low": 1.5}], 0.8 / 21.5


def test_the_best_design_and_the_price_of_a_limit(sparrow, formula):
    study = optimize(study_of(sparrow, BOUNDS, constraints=STABLE))
    assert study.best.values == pytest.approx((BEST_SPAN, 0.05), abs=1e-5) and study.usable(study.best) and study.finished == "settled"
    assert study.designs[0].values == (0.06, 0.045) and study.designs[0].iteration == 0
    report = study.report()
    assert report["designs"][report["best"]]["metrics"]["apogee"] == pytest.approx(700 - 4000 * BEST_SPAN, abs=0.05)
    assert report["slopes"]["apogee"] == pytest.approx([-4000.0, 0.0], abs=1e-6) and report["slopes"]["min_stability"][0] == pytest.approx(21.5, rel=1e-3)
    assert report["limits"] == [{"metric": "min_stability", "low": 1.5, "price": pytest.approx(4000 / 21.5, rel=1e-3)}], "metres of apogee for one calibre"
    looser = optimize(study_of(sparrow, BOUNDS, constraints=[{"metric": "min_stability", "low": 1.4}]))
    assert looser.best.metrics["apogee"] - study.best.metrics["apogee"] == pytest.approx(0.1 * 4000 / 21.5, abs=0.1)
    assert any(note.key == "problems" and "most of them because of this: fins of" in note.text for note in study.notes())
    # Along the front more stability is only to be had for less apogee.
    front = [study.designs[k].metrics for k in report["front"]]
    order = np.argsort([m["min_stability"] for m in front])
    assert report["best"] in report["front"] and len(front) > 5 and (np.diff([front[k]["apogee"] for k in order]) < 0.0).all()


def test_more_of_a_goal_is_better(sparrow, monkeypatch):
    """Longer fins let it withstand more wind here, and cost height."""
    monkeypatch.setattr(Bench, "measure", lambda self, values: ({"wind_limit": 5.0 + 50.0 * values[0], "apogee": 700.0 - 4000.0 * values[0]}, ""))
    study = optimize(study_of(sparrow, {SPAN: (0.03, 0.1)}, objective="maximize_wind", constraints=[{"metric": "apogee", "low": 500.0}], population=6))
    assert study.best.values[0] == pytest.approx(0.05, abs=1e-5) and study.prices()[0] == pytest.approx(50.0 / 4000.0, rel=1e-3)


def test_a_target_is_met_and_then_the_search_stops(sparrow, formula):
    study = optimize(study_of(sparrow, BOUNDS, objective="target_apogee", target=450.0, constraints=STABLE))
    assert study.best.metrics["apogee"] == pytest.approx(450.0, abs=0.05) and study.usable(study.best) and study.finished == "target"
    assert np.isnan(study.prices()).all(), "a target that is met has no price"


def test_limits_that_cannot_be_kept(sparrow, formula):
    study = optimize(study_of(sparrow, BOUNDS, constraints=[{"metric": "min_stability", "low": 5.0}]))
    assert not study.usable(study.best) and study.best.values[0] == pytest.approx(0.09, abs=0.004) and study.best.values[1] == pytest.approx(0.05, abs=1e-3)
    assert any(note.key == "limits" and "In the closest one min_stability is 2." in note.text for note in study.notes())


def test_the_job_leaves_its_results_in_the_run(sparrow, formula, tmp_path):
    run = jobs.create_job(RunStore(tmp_path / "runs"), "optimize", study_of(sparrow, BOUNDS, constraints=STABLE, iterations=6, name="fins"))
    summary = jobs.execute(run)
    assert run.info["status"] == "done" and summary["usable"] and summary["metrics"]["min_stability"]["after"] == pytest.approx(1.5, abs=0.01)
    assert summary["variables"][SPAN] == {"before": 0.06, "after": pytest.approx(BEST_SPAN, abs=1e-3), "unit": "m"} and summary["metrics"]["apogee"]["after"] > summary["metrics"]["apogee"]["before"]
    best = VehicleSpec.from_yaml(run.path / "artifacts" / "vehicle.yaml")
    assert best.name == "Sparrow (fins)" and best.stages[0].parts[0].span == summary["variables"][SPAN]["after"]
    assert compile_vehicle(best, base_dir=CONFIGS / "vehicles").warnings == []
    designs = json.loads((run.path / "artifacts" / "designs.json").read_text())
    assert len(designs["designs"]) == summary["designs"] and designs["designs"][0]["iteration"] == 0 and designs["variables"][0]["label"] == "fins span"
    assert {len(d["values"]) for d in designs["designs"]} == {2} and any(d["problem"] and not d["usable"] and d["metrics"] == {} for d in designs["designs"])
    metrics = run.metrics()
    assert [row["iteration"] for row in metrics] == list(range(1, len(metrics) + 1)) and metrics[0].keys() >= {"apogee", "min_stability", "fins span", "fins sweep", "usable", "designs"}
    assert metrics[-1]["apogee"] >= metrics[0]["apogee"]
    assert json.loads((run.path / "artifacts" / "flights.json").read_text())["saved"] == [0, 1] and Flight.load(run.path / "artifacts" / "flights" / "1.npz").event("landing")


def test_a_stopped_study_keeps_what_it_has(sparrow, formula, tmp_path, monkeypatch):
    run = jobs.create_job(RunStore(tmp_path / "runs"), "optimize", study_of(sparrow, BOUNDS, constraints=STABLE))
    monkeypatch.setattr(type(run), "should_stop", lambda self: len(self.metrics()) >= 2)
    summary = jobs.execute(run)
    assert run.info["status"] == "stopped" and summary["finished"] == "stopped" and 17 < summary["designs"] <= 33 and (run.path / "artifacts" / "vehicle.yaml").exists()


def test_a_vehicle_that_cannot_fly_as_it_is(sparrow, formula, tmp_path):
    """Its fins break, and it lies outside the bounds of the study. The best design is flight 1 all the same."""
    document = sparrow.model_dump(mode="json", by_alias=True)
    document["stages"][0]["parts"][0]["span"] = 0.12
    run = jobs.create_job(RunStore(tmp_path / "runs"), "optimize", study_of(VehicleSpec.model_validate(document), BOUNDS, constraints=STABLE, iterations=3))
    summary = jobs.execute(run)
    assert summary["usable"] and summary["metrics"]["apogee"]["before"] is None and summary["variables"][SPAN]["before"] == 0.12
    flights = json.loads((run.path / "artifacts" / "flights.json").read_text())
    assert flights["saved"] == [1] and flights["flights"][0]["outcome"] == "failed" and flights["flights"][1]["apogee"] == 100.0


def test_a_study_stopped_at_once(sparrow, formula):
    calls = iter([False, True])
    study = optimize(study_of(sparrow, {SPAN: (0.07, 0.08), SWEEP: (0.0, 0.05)}, constraints=STABLE), should_stop=lambda: next(calls))
    assert study.finished == "stopped" and len(study.designs) == 1 and study.best is study.designs[0] and study.report()["best"] == 0


def test_nothing_can_be_built(sparrow, monkeypatch):
    monkeypatch.setattr(Bench, "measure", lambda self, values: ({}, "the glue does not hold"))
    with pytest.raises(ValueError, match="none of the first 1. designs can be built and flown.*the glue does not hold"):
        optimize(study_of(sparrow, BOUNDS))


# --- with real flights ----------------------------------------------------------------------


@pytest.mark.slow
def test_the_best_fins_against_trying_them_all(sparrow):
    """Highest apogee with 1.5 calibres of static margin. Larger fins cost height; sweep moves them back and costs nothing."""
    from scipy.optimize import brentq

    spec = study_of(sparrow, {SPAN: (0.03, 0.10), SWEEP: (0.0, 0.09)}, constraints=STABLE)
    study = optimize(spec, base_dir=CONFIGS / "missions")
    best, bench = study.best, study.bench
    assert study.usable(best) and best.metrics["apogee"] > study.designs[0].metrics["apogee"] + 15.0

    grid = [bench.measure((span, sweep))[0] for span in np.linspace(0.03, 0.10, 6) for sweep in np.linspace(0.0, 0.09, 4)]
    assert max(m["apogee"] for m in grid if m["min_stability"] >= 1.5) < best.metrics["apogee"]
    # On the edge of the box, which is where the best one of the grid lies, the limit alone decides.
    span = brentq(lambda s: bench.measure((s, 0.09))[0]["min_stability"] - 1.5, 0.04, 0.06, xtol=1e-6)
    assert best.values == pytest.approx((span, 0.09), abs=2e-5)
    assert best.metrics["apogee"] == pytest.approx(bench.measure((span, 0.09))[0]["apogee"], abs=0.05)
    # The price of the limit is the height that a tenth of a calibre less gives, found by the same means.
    span = brentq(lambda s: bench.measure((s, 0.09))[0]["min_stability"] - 1.4, 0.04, 0.06, xtol=1e-6)
    assert 0.1 * study.prices()[0] == pytest.approx(bench.measure((span, 0.09))[0]["apogee"] - best.metrics["apogee"], rel=0.1)


@pytest.mark.slow
def test_several_processes_find_the_same(sparrow):
    spec = study_of(sparrow, {SPAN: (0.03, 0.10)}, constraints=STABLE, population=6, iterations=2)
    alone, together = (optimize(spec, base_dir=CONFIGS / "missions", processes=n) for n in (1, 2))
    assert [d.values for d in alone.designs] == [d.values for d in together.designs]
    for a, b in zip(alone.designs, together.designs):
        assert a.metrics == pytest.approx(b.metrics, rel=1e-9) and a.problem == b.problem


@pytest.mark.slow
def test_the_strongest_wind_in_a_mission():
    """A mission with the same autopilot stays within 30 degrees of the vertical in a little less wind than the limit, and not in a little more."""
    atlas = VehicleSpec.from_yaml(CONFIGS / "vehicles" / "atlas.yaml")
    rod = {"mode": "rail", "rail_length": 1.8}
    bench = Bench(study_of(atlas, {TUBE: (0.6, 0.9)}, objective="maximize_wind", launch=rod))
    for length in (0.65, 0.8):          # of which the first goes over at once
        metrics, problem = bench.measure([length])
        assert problem == "" and 8.0 < metrics["wind_limit"] < 14.0 and 0.0 < metrics["nozzle_use"] < 0.5
        for share, upright in ((0.985, True), (1.015, False)):
            flight = run_mission(MissionSpec(
                vehicle=bench.vehicle([length]), launch=rod, environment={"wind": {"model": "power_law", "speed": share * metrics["wind_limit"]}},
                controller={"type": "lqr"}, estimator={"type": "truth"}, simulation={"stop": "burnout"})).flights[0]
            assert (flight.summary["max_tilt"] < np.radians(30.0)) == upright


@pytest.mark.slow
def test_a_steered_rocket():
    """Atlas flies in every design, although it is unstable, and a shorter tube takes it higher."""
    atlas = VehicleSpec.from_yaml(CONFIGS / "vehicles" / "atlas.yaml")
    study = optimize(study_of(atlas, {TUBE: (0.70, 0.90)}, constraints=[{"metric": "thrust_to_weight", "low": 1.5}], population=4, iterations=3), base_dir=CONFIGS / "missions")
    assert not any(d.problem for d in study.designs) and all(d.metrics["min_stability"] < 0.0 and d.metrics["apogee"] > 60.0 for d in study.designs)
    assert study.best.values[0] < 0.75 and study.best.metrics["apogee"] > study.designs[0].metrics["apogee"]
