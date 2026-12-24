"""Missions from the specification to the files of a run."""

import json
import math
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from control.hopper import hopper
from flight_vehicles import VACUUM, chute, motor, stage, vehicle

import ember_sim.sim.mission as mission_module
from ember_sim import jobs
from ember_sim.core.params import PARAM_INDEX, EpisodeParams
from ember_sim.dynamics import compiled
from ember_sim.runs import RunStore
from ember_sim.sim.dispersion import sample_dispersions
from ember_sim.sim.flight import FlightSimulator
from ember_sim.sim.mission import build_simulator, dispersions_of, run_mission
from ember_sim.sim.result import Flight
from ember_sim.sim.statistics import HEADLINES
from ember_sim.spec import DispersionSpec, EstimatorSpec, LaunchSpec, MissionSpec, PidSpec, SimulationSpec, VehicleSpec
from ember_sim.spec.vehicle import Structure
from ember_sim.studio.configs import load_job


@pytest.fixture(autouse=True)
def no_compiler(request, monkeypatch):
    """Building native code for the small vehicles here would take longer than flying them."""
    if "slow" not in request.keywords:
        monkeypatch.setattr(compiled, "CompiledPlant", lambda plant: plant)


def mission(**kw) -> MissionSpec:
    """A hop in vacuum with a parachute that finds no air, dispersed in thrust."""
    dispersions = DispersionSpec(parameters={"thrust_scale": {"low": 0.9, "high": 1.1}, "launch_tilt": {"low": -0.05, "high": 0.05}})
    settings = SimulationSpec(rtol=1e-4, atol=1e-5, output_rate=20, physics=VACUUM)
    return MissionSpec(**{"name": "hop", "vehicle": vehicle(stage(motors=[motor(burn=0.5)], parts=[chute()])), "launch": LaunchSpec(mode="pad"),
                          "simulation": settings, "dispersions": dispersions, "seed": 3, **kw})


def test_one_flight():
    r = run_mission(mission())
    assert list(r.flights) == [0] and r.nominal.parameters == {} and r.rows[0]["outcome"] == "landed"
    assert r.statistics["count"] == 1 and r.statistics["numbers"]["apogee"]["nominal"] == r.nominal.summary["apogee"] == r.rows[0]["apogee"]


def test_a_batch_does_not_depend_on_how_it_is_split(monkeypatch):
    whole = run_mission(mission(flights=7))
    monkeypatch.setattr(mission_module, "_BATCH", (3, 4))
    monkeypatch.setattr(mission_module, "_KEPT_FLIGHTS", 5)
    fractions = []
    split = run_mission(mission(flights=7), progress=lambda fraction, text: fractions.append(fraction))
    assert list(whole.flights) == list(range(7)) and list(split.flights) == list(range(5)), "not every time history is kept"
    assert len(split.rows) == 7 and fractions == sorted(fractions)
    for a, b in zip(whole.rows, split.rows):
        assert a["outcome"] == b["outcome"] and a["parameters"] == b["parameters"]
        np.testing.assert_allclose([a[k] for k in HEADLINES], [b[k] for k in HEADLINES], rtol=1e-6, atol=1e-9)
    assert whole.rows[0]["parameters"] == {} and whole.rows[1]["parameters"].keys() == {"thrust_scale", "launch_tilt"}
    apogees = [r["apogee"] for r in whole.rows]
    assert np.corrcoef([r["parameters"].get("thrust_scale", 1.0) for r in whole.rows], apogees)[0, 1] > 0.99


def test_flights_that_nobody_has_said_more_about_differ_in_all_that_matters_to_them():
    groups = lambda **kw: {PARAM_INDEX[name].group for name in run_mission(mission(flights=2, dispersions=None, **kw)).rows[1]["parameters"]}  # noqa: E731
    assert groups() == {"motor", "mass", "aero", "air", "launch", "recovery"}, "nobody steers it, and it comes down on a parachute"
    assert "recovery" not in groups(simulation=SimulationSpec(stop="apogee", physics=VACUUM))
    steered = mission(vehicle=hopper(), dispersions=None, controller=PidSpec(), estimator=EstimatorSpec(type="mahony"))
    varied = dispersions_of(steered, build_simulator(steered, native=False).vehicle).parameters
    assert {"gimbal_bias", "gyro_bias", "deploy_delay"} < varied.keys()


def test_unsuccessful_flights_are_kept_beyond_the_limit(monkeypatch):
    monkeypatch.setattr(mission_module, "_KEPT_FLIGHTS", 2)
    heavy = DispersionSpec(parameters={"thrust_scale": {"low": 0.2, "high": 0.45}})       # weight takes 0.33 of the thrust
    r = run_mission(mission(flights=12, dispersions=heavy))
    stayed = [n for n, row in enumerate(r.rows) if row["outcome"] == "no_liftoff"]
    assert 2 < len(stayed) < 11 and set(r.flights) == {0, 1, *stayed}
    assert r.statistics["landed_rate"] == pytest.approx(1 - len(stayed) / 12) and r.statistics["outcomes"]["no_liftoff"] == len(stayed)


def test_getting_ready_leaves_no_trace():
    """A job that draws unseeded random numbers has to draw the same ones whether or not its process was made ready before."""
    state, threads, grad = torch.random.get_rng_state(), torch.get_num_threads(), torch.is_grad_enabled()
    mission_module.prepare.__wrapped__()
    assert torch.equal(state, torch.random.get_rng_state()) and torch.get_default_dtype() == torch.float32
    assert (threads, grad) == (torch.get_num_threads(), torch.is_grad_enabled())


@pytest.mark.slow
def test_getting_ready_leaves_nothing_to_load():
    """In a process of its own, because this one has loaded everything."""
    fly_two = """
import sys, torch
from pathlib import Path
from ember_sim.core.params import EpisodeParams
from ember_sim.sim.mission import build_simulator, prepare
from ember_sim.spec import LqrSpec, PidSpec, SimulationSpec
from ember_sim.studio.configs import load_job
mission = load_job("flight", Path(sys.argv[1])).model_copy(update={"simulation": SimulationSpec(t_max=0.05)})
prepare()
ready = set(sys.modules)
for controller in (PidSpec(), LqrSpec()):
    build_simulator(mission.model_copy(update={"controller": controller}), native=False).fly(EpisodeParams.nominal(1, dtype=torch.float64))
print(*sorted(set(sys.modules) - ready))
"""
    example = Path(__file__).parents[2] / "configs" / "missions" / "atlas-hop.yaml"
    late = subprocess.run([sys.executable, "-c", fly_two, example], stdout=subprocess.PIPE, text=True, check=True).stdout.split()
    assert late == []


def test_the_job_leaves_its_results_in_the_run(tmp_path):
    run = jobs.create_job(RunStore(tmp_path), "flight", mission(flights=6))
    summary = jobs.execute(run)
    assert run.info["status"] == "done" and run.info["summary"]["flights"] == 6 and summary["landed_rate"] == 1.0
    written = json.loads((run.path / "artifacts" / "flights.json").read_text())
    apogees = [row["apogee"] for row in written["flights"]]
    # A number of a batch is the median. That of the nominal flight has another place, so that nobody takes one for the other.
    assert summary.keys() == {"flights", "landed_rate", "outcomes", "spread", "nominal"} and run.info["summary"].keys() == summary.keys()
    assert summary["spread"]["apogee"].keys() == {"p50", "p5", "p95", "mean", "std"} and summary["spread"]["apogee"]["p50"] == pytest.approx(np.median(apogees), rel=1e-5)
    assert summary["nominal"]["outcome"] == "landed" and summary["nominal"]["apogee"] == pytest.approx(apogees[0], rel=1e-5) and "rail_exit_speed" not in summary["nominal"]
    assert summary["spread"]["burnout_time"]["p50"] == pytest.approx(summary["nominal"]["burnout_time"]), "also what is the same in every flight"
    assert written["saved"] == list(range(6)) and len(written["flights"]) == 6 and written["statistics"]["count"] == 6
    assert written["flights"][0]["rail_exit_speed"] is None, "JSON has no NaN"
    for n in written["saved"]:
        flight = Flight.load(run.path / "artifacts" / "flights" / f"{n}.npz")
        assert flight.summary["apogee"] == pytest.approx(written["flights"][n]["apogee"], rel=1e-5) and flight.event("landing")
        assert len(flight.time) == len(flight.data["altitude"])


def test_flights_that_end_at_the_top_have_not_landed(tmp_path):
    up = SimulationSpec(rtol=1e-4, atol=1e-5, output_rate=20, physics=VACUUM, stop="apogee")
    run = jobs.create_job(RunStore(tmp_path), "flight", mission(flights=3, simulation=up))
    summary = jobs.execute(run)
    assert summary["outcomes"] == {"ended": 3} and "landed_rate" not in summary and summary["spread"]["apogee"]["p50"] > 1.0


def test_a_stopped_job_keeps_what_is_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(mission_module, "_BATCH", (2, 2))
    run = jobs.create_job(RunStore(tmp_path), "flight", mission(flights=8))
    monkeypatch.setattr(type(run), "should_stop", lambda self: (self.path / "artifacts" / "flights.json").exists())
    summary = jobs.execute(run)
    assert run.info["status"] == "stopped" and summary["flights"] == 2
    run = jobs.create_job(RunStore(tmp_path), "flight", mission())
    monkeypatch.setattr(type(run), "should_stop", lambda self: True)
    assert jobs.execute(run) == {}


def test_identical_flights_are_pointed_out(tmp_path):
    run = jobs.create_job(RunStore(tmp_path), "flight", mission(flights=2, dispersions=DispersionSpec(enabled=False)))
    jobs.execute(run)
    assert any("same parameters" in m["text"] for m in run.messages())


def test_canopies_that_open_too_fast_are_counted(tmp_path):
    """These open at burnout, while the rocket still climbs at more than 20 m/s."""
    early = vehicle(stage(motors=[motor(burn=1.0)], parts=[chute("burnout", name="charge")]))
    run = jobs.create_job(RunStore(tmp_path), "flight", mission(flights=3, vehicle=early))
    jobs.execute(run)
    nominal, batch = (next(m["text"] for m in run.messages() if start in m["text"]) for start in ("nominal flight", "3 of 3"))
    assert "'charge' opens at 2" in nominal and "s before the apogee; a thin canopy may tear from 15 m/s on" in nominal
    assert batch.startswith("3 of 3 flights open their first recovery device at more than 15 m/s") and batch.endswith("3 of them before the apogee")


def test_the_airframe_bends_only_for_a_flight_computer(root):
    """It is stiff, so following its vibration takes much longer than the flight, and nothing else feels it."""
    spec = VehicleSpec.from_yaml(root / "configs" / "vehicles" / "sparrow.yaml")
    spec = spec.model_copy(update={"structure": Structure(flexible=True)})
    alone, watched = (build_simulator(MissionSpec(vehicle=spec, estimator=EstimatorSpec(type=name)), native=False) for name in ("truth", "mahony"))
    assert "flex" not in alone.bodies[0].plant.layout and "flex" in watched.bodies[0].plant.layout


def test_a_delay_there_is_no_room_for_is_refused(root):
    sim = build_simulator(MissionSpec.from_yaml(root / "configs" / "missions" / "atlas-hop.yaml"), base_dir=root / "configs" / "missions", native=False)
    with pytest.raises(ValueError, match="no room for a control_delay of 0.08 s, only for 0.05 s"):
        sim.fly(EpisodeParams.nominal(1, dtype=torch.float64).replace(control_delay=0.08))


def test_the_flight_computer_runs_only_when_there_is_something_to_do(root):
    folder = root / "configs" / "missions"
    free = MissionSpec(vehicle="atlas", launch=LaunchSpec(mode="pad"))
    assert build_simulator(free, base_dir=folder).loop is None
    watched = build_simulator(free.model_copy(update={"estimator": free.estimator.model_copy(update={"type": "mahony"})}), base_dir=folder)
    assert watched.loop is not None and watched.loop.controller is None
    steered = build_simulator(free.model_copy(update={"controller": PidSpec()}), base_dir=folder)
    assert steered.loop.controller is not None and steered.loop.dt == pytest.approx(0.01)
    with pytest.raises(FileNotFoundError, match="no vehicle file 'nobody'"):
        build_simulator(MissionSpec(vehicle="nobody"), base_dir=folder)


def examples(root):
    return sorted((root / "configs" / "missions").glob("*.yaml"))


def test_example_missions_can_be_built(root):
    assert len(examples(root)) >= 4
    for path in examples(root):
        spec = load_job("flight", path)
        sim = build_simulator(spec)
        assert sim.timeline.devices, f"{path.name} comes down without a parachute"
        assert spec.flights == 1 or spec.dispersions.enabled and spec.dispersions.parameters


@pytest.mark.slow
def test_example_missions_come_home(root):
    for path in examples(root):
        nominal = run_mission(load_job("flight", path, ["flights=1"])).nominal
        row = nominal.summary
        assert nominal.event("landing") and nominal.event("deploy") and not nominal.event("lost_control"), path.name
        assert row["apogee"] > 50 and row["landing_speed"] < 12 and math.isfinite(row["drift"]), path.name


@pytest.mark.slow
@pytest.mark.filterwarnings("error::RuntimeWarning")    # there is one if the native code cannot be had
def test_native_code_flies_like_the_plant(root, monkeypatch):
    monkeypatch.setattr(compiled, "CompiledPlant", partial(compiled.CompiledPlant, background=False))
    mission = load_job("flight", root / "configs" / "missions" / "atlas-monte-carlo.yaml", ["simulation.stop=apogee"])
    native = build_simulator(mission)
    eager = FlightSimulator(native.vehicle, native.settings, native.launch, native.loop)
    ep = sample_dispersions(mission.dispersions, 3)
    for a, b in zip(native.fly(ep), eager.fly(ep)):
        assert [e.name for e in a.events] == [e.name for e in b.events]
        np.testing.assert_allclose(a.time, b.time, atol=1e-6)
        np.testing.assert_allclose(a.data["position"], b.data["position"], atol=1e-5)
        np.testing.assert_allclose(a.data["gimbal_command"], b.data["gimbal_command"], atol=1e-6)
