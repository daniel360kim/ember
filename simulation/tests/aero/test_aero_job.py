"""The job "aero": what it solves, what it leaves behind, and what survives when something goes wrong."""

import json
import math
import time

import numpy as np
import pytest

from ember_sim import jobs
from ember_sim.aero import AeroDatabase, build_aero, cfd, static_coefficients, su2
from ember_sim.aero.run import conditions
from ember_sim.aero.solution import FlowSolution
from ember_sim.geometry import build_geometry
from ember_sim.runs import RunStore
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import AeroRunSpec, VehicleSpec

VEHICLE = {
    "name": "Dart",
    "stages": [{
        "body": [{"type": "nose_cone", "length": 0.1, "diameter": 0.04}, {"type": "body_tube", "length": 0.2, "diameter": 0.04}],
        "parts": [{"type": "fin_set", "count": 4, "root_chord": 0.05, "tip_chord": 0.03, "span": 0.04, "sweep": 0.02}],
    }],
}
DEG = math.radians(1.0)


def spec(**settings) -> AeroRunSpec:
    return AeroRunSpec(**{"vehicle": VEHICLE, "panels": 500, **settings})


@pytest.fixture
def new_run(tmp_path):
    return lambda **settings: jobs.create_job(RunStore(tmp_path / "runs"), "aero", spec(**settings))


@pytest.fixture
def geometry():
    return build_geometry(VehicleSpec.model_validate(VEHICLE).stages).geometry


def found(run) -> list[dict]:
    return json.loads((run.path / "artifacts" / "flow.json").read_text())


def database(run) -> AeroDatabase:
    return AeroDatabase.load(run.path / "artifacts" / "database.json")


def solver(monkeypatch, behaviour=lambda case: {}, steps=3):
    """Puts something quick in the place of the built-in CFD. ``behaviour`` returns what is special about a case, or raises."""
    solved = []

    def run_cfd(g, case, progress=None, should_stop=None):
        special, stopped = behaviour(case), False
        for k in range(steps):
            time.sleep(0.001)
            progress(cfd.CfdProgress((k + 1) / 20, 8 * (k + 1), 0.1**k, 0.5, 10.0 * case.alpha, 1.0, 0.1))
            stopped = stopped or should_stop()
        solved.append(case)
        info = {"converged": not stopped, "stopped": stopped, "seconds": 0.1, "cells": 1000, "warnings": ["edges are blurred"], **special}
        return FlowSolution(case.method, case.mach, case.alpha, 0.5, 10.0 * case.alpha, 20.0 * case.alpha, case.phi, info=info)

    monkeypatch.setattr(cfd, "run_cfd", run_cfd)
    return solved


# --- the grid ---------------------------------------------------------------------------------------------


def test_every_flow_is_solved_once():
    """Mach number by Mach number. Flying straight, a rocket meets the same air whatever its roll angle."""
    grid = conditions(spec(machs=[0.3, 0.1, 0.3], alphas_deg=[0, 4], phis_deg=[0, 45]))
    assert [(c.mach, round(c.alpha / DEG, 6), round(c.phi / DEG, 6)) for c in grid] == [
        (0.3, 0.0, 0.0), (0.3, 4.0, 0.0), (0.3, 4.0, 45.0), (0.1, 0.0, 0.0), (0.1, 4.0, 0.0), (0.1, 4.0, 45.0)]
    assert [str(c) for c in grid[:3]] == ["Mach 0.3 at 0 deg", "Mach 0.3 at 4 deg", "Mach 0.3 at 4 deg and 45 deg of roll"]


@pytest.mark.parametrize("settings, message", [
    (dict(solver="panel", machs=[0.3, 0.95]), "panel method covers Mach 0 to 0.9"), (dict(solver="panel", alphas_deg=[4, 40]), "angles of attack from 0 to 30 deg"),
    (dict(solver="lbm", machs=[0.1, 0.8]), "lattice Boltzmann"), (dict(solver="euler", machs=[0.3], alphas_deg=[-4]), "phi instead of a negative angle"),
    (dict(solver="su2_axisymmetric", alphas_deg=[0, 4]), "alphas_deg to"), (dict(solver="su2_3d", alphas_deg=[4, 120]), "between 0 and pi / 2"),
])
def test_what_a_solver_does_not_cover_is_refused_before_anything_is_solved(new_run, settings, message):
    run = new_run(**settings)
    with pytest.raises(ValueError, match=message):
        jobs.execute(run)
    assert run.info["status"] == "failed" and message.split()[0] in run.info["error"]
    assert not (run.path / "artifacts" / "flow").exists()


# --- the panel method ---------------------------------------------------------------------------------------


def test_a_panel_run_leaves_solutions_pictures_and_a_database(new_run, geometry):
    run = new_run(machs=[0.1, 0.5], alphas_deg=[0, 4], altitude=1000.0)
    summary = jobs.execute(run)
    assert run.info["status"] == "done" and summary["conditions"] == summary["converged"] == 4

    entries = found(run)
    assert [e["n"] for e in entries] == [0, 1, 2, 3] and {e["source"] for e in entries} == {"panel"}
    for e in entries:
        solution = FlowSolution.load(run.path / "artifacts" / "flow" / f"{e['n']}.npz")
        assert (solution.mach, solution.alpha) == (e["mach"], e["alpha"]) and solution.cn == e["cn"] and e["ca"] is None
        assert solution.slices[0].fields["velocity"].shape[-1] == 3 and len(solution.cp) == len(solution.mesh.faces)

    db = database(run)
    assert db.matches(geometry) and [p.mach for p in db.points] == [0.1, 0.1, 0.5, 0.5] and all(p.altitude == 1000.0 for p in db.points)
    row = summary["solutions"]["Mach 0.5 at 4 deg"]
    assert row["cn"] == pytest.approx(entries[3]["cn"], abs=1e-6) and 0.0 < row["cp"] < 0.15
    ours = static_coefficients(build_aero(geometry), 0.5, 4 * DEG)
    assert row["built-in cn"] == pytest.approx(float(ours["cn"]), abs=1e-6) and row["built-in cp"] == pytest.approx(float(ours["z_cp"]), abs=1e-6)
    assert summary["solutions"]["Mach 0.1 at 0 deg"]["cp"] is None, "a quotient of two roundings"
    assert build_aero(geometry, database=db).correction is not None


def test_a_vehicle_that_names_the_database_flies_with_it(new_run, geometry):
    run = new_run(machs=[0.3], alphas_deg=[2])
    jobs.execute(run)
    vehicle = VehicleSpec.model_validate(VEHICLE | {"aero": {"database": "database.json"}})
    flown = compile_vehicle(vehicle, base_dir=run.path / "artifacts").configurations[0].plant.aero
    cn = [float(static_coefficients(m, 0.3, 2 * DEG)["cn"]) for m in (flown, build_aero(geometry, database=database(run)), build_aero(geometry))]
    assert cn[0] == pytest.approx(cn[1], rel=1e-9) and abs(cn[0] / cn[2] - 1.0) > 1e-3


def test_a_database_is_only_written_when_asked_for(new_run):
    run = new_run(save_database=False)
    jobs.execute(run)
    assert len(found(run)) == 2 and not (run.path / "artifacts" / "database.json").exists()


# --- solvers that iterate, and what can go wrong ---------------------------------------------------------------


def test_what_flights_have_shown_stays_out_of_the_comparison(new_run, monkeypatch, geometry):
    """A solver knows nothing of the factor that a calibration has found for the drag."""
    solver(monkeypatch)
    summary = jobs.execute(new_run(solver="lbm", machs=[0.1], alphas_deg=[0], vehicle=VEHICLE | {"aero": {"drag_factor": 1.5}}))
    row, = summary["solutions"].values()
    assert row["built-in ca"] == pytest.approx(float(static_coefficients(build_aero(geometry), 0.1, 0.0)["ca"]), rel=1e-3)


def test_settings_reach_the_solver(new_run, monkeypatch):
    cases = solver(monkeypatch)
    jobs.execute(new_run(solver="euler", machs=[0.8], alphas_deg=[4], phis_deg=[45], altitude=500.0, cells_per_diameter=32, max_steps=90, device="cpu"))
    assert cases == [cfd.CfdCase(0.8, 4 * DEG, 45 * DEG, altitude=500.0, cells_per_diameter=32, solver="euler", max_steps=90, device="cpu")]


def test_convergence_can_be_followed(new_run, monkeypatch):
    """The iterations count on from one flow to the next. The share of the work that is done never falls."""
    monkeypatch.setattr("ember_sim.aero.run._OFTEN", 0.0)
    solver(monkeypatch)
    run = new_run(solver="auto", machs=[0.1, 0.8], alphas_deg=[4])
    seen = []
    progress = run.progress
    monkeypatch.setattr(run, "progress", lambda fraction, text="": (seen.append((fraction, text)), progress(fraction, text)))
    jobs.execute(run)
    rows = run.metrics()
    assert [r["iteration"] for r in rows] == [8, 16, 24, 32, 40, 48]
    assert [r["condition"] for r in rows] == 3 * ["Mach 0.1 at 4 deg"] + 3 * ["Mach 0.8 at 4 deg"]
    assert rows[1]["residual"] == pytest.approx(0.1) and {"ca", "cn", "cm"} < rows[0].keys()
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions) and fractions[-1] < 1.0
    assert seen[-1][1] == "Mach 0.8 at 4 deg, 2 of 2: step 24 of at most 160"
    first, second = (max(f for f, text in seen if text.startswith(name)) for name in ("Mach 0.1", "Mach 0.8"))
    assert first < 0.3 and second == pytest.approx(0.5 + 0.5 * 0.95), "the second flow is expected to settle as soon as the first"


def test_a_flow_that_fails_does_not_take_the_others_with_it(new_run, monkeypatch):
    def behaviour(case):
        if case.mach == 0.8:
            raise ArithmeticError("the solution diverged after 7 steps")
        return {"converged": case.mach != 1.2}

    solver(monkeypatch, behaviour)
    run = new_run(solver="euler", machs=[0.5, 0.8, 1.2, 2.0], alphas_deg=[4])
    summary = jobs.execute(run)
    assert run.info["status"] == "done" and (summary["conditions"], summary["converged"]) == (4, 2)
    assert [e.get("n") for e in found(run)] == [0, None, 1, 2]
    assert found(run)[1]["error"] == "the solution diverged after 7 steps" and found(run)[2]["converged"] is False
    db = database(run)
    assert [p.mach for p in db.points] == [0.5, 2.0], "what has not converged is no result"
    assert "Mach 0.8 at 4 deg left out: the solution diverged" in db.description and "Mach 1.2 at 4 deg left out" in db.description
    said = [(m["level"], m["text"]) for m in run.messages()]
    assert ("error", "Mach 0.8 at 4 deg: the solution diverged after 7 steps") in said
    assert sum("edges are blurred" in text for _, text in said) == 1, "what holds for all of them is said once"


def test_a_run_without_any_solution_has_failed(new_run, monkeypatch):
    def behaviour(case):
        raise MemoryError("90 million cells need about 38 GB")

    solver(monkeypatch, behaviour)
    run = new_run(solver="euler", machs=[0.5, 0.8])
    with pytest.raises(RuntimeError, match="90 million cells"):
        jobs.execute(run)
    assert run.info["status"] == "failed" and "38 GB" in run.info["error"] and "error" in found(run)[0]


def test_stopping_keeps_what_is_there(new_run, monkeypatch):
    """The flow at work is kept as far as it got, but not as a result."""
    run = new_run(solver="euler", machs=[0.5, 0.8, 1.2], alphas_deg=[4])
    solver(monkeypatch, lambda case: (run.request_stop() if case.mach == 0.8 else None) or {})
    summary = jobs.execute(run)
    assert run.info["status"] == "stopped" and summary["converged"] == 1
    assert [e["converged"] for e in found(run)] == [True, False] and [p.mach for p in database(run).points] == [0.5]


def test_results_survive_a_job_that_is_killed(new_run, monkeypatch):
    def behaviour(case):
        if case.mach == 0.8:
            raise KeyboardInterrupt
        return {}

    solver(monkeypatch, behaviour)
    run = new_run(solver="euler", machs=[0.5, 0.8], alphas_deg=[4])
    with pytest.raises(KeyboardInterrupt):
        jobs.execute(run)
    assert len(found(run)) == 1 and len(database(run).points) == 1


# --- SU2 ------------------------------------------------------------------------------------------------------


def test_su2_gets_all_conditions_at_once(new_run, monkeypatch):
    """They share meshes. What does not come back is reported with SU2's own reason."""
    asked = {}

    def su2_database(g, cases, workdir, progress=None, should_stop=None, *, options=None, on_solution=None, include_unconverged=False):
        asked.update(cases=list(cases), workdir=workdir, options=options)
        db = AeroDatabase.for_geometry(g, f"SU2, 1 of 2 cases\nSU2 failed on {asked['cases'][1].label}: it ran out of memory")
        c = asked["cases"][0]
        progress(su2.Su2Progress(c, 0.1, 70, 1e-4, 0.4, None, None))
        asked.update(said=run.info["progress_text"])
        on_solution(FlowSolution(c.source, c.mach, c.alpha, 0.4, 0.0, 0.0, c.phi, info={"converged": True, "warnings": []}))
        return db

    monkeypatch.setattr(su2, "su2_database", su2_database)
    run = new_run(solver="su2_axisymmetric", machs=[0.3, 0.6], alphas_deg=[0], altitude=200.0, ranks=2, refine=1.5, max_steps=700)
    jobs.execute(run)
    assert [(c.mach, c.solver, c.turbulence, c.altitude) for c in asked["cases"]] == [(0.3, "axisymmetric", "sst", 200.0), (0.6, "axisymmetric", "sst", 200.0)]
    assert asked["options"] == su2.Su2Options(ranks=2, refine=1.5, max_iterations=700) and asked["workdir"].is_relative_to(run.path)
    assert asked["said"] == "Mach 0.3 at 0 deg, 1 of 2: step 70 of at most 700"
    assert [(row["iteration"], row["residual"], row["ca"]) for row in run.metrics()] == [(70, 1e-4, 0.4)]
    (point,) = database(run).points
    assert point.source == "su2-rans" and point.altitude == 200.0 and point.ca == 0.4
    assert found(run)[1]["mach"] == 0.6 and "ran out of memory" in found(run)[1]["error"]


# --- the real thing ----------------------------------------------------------------------------------------------


def test_the_built_in_solver_through_the_job(new_run, geometry):
    """Too coarse and too short to be right, but everything is where it belongs."""
    run = new_run(solver="euler", machs=[2.0], alphas_deg=[4], cells_per_diameter=8, max_steps=12)
    jobs.execute(run)
    (entry,) = found(run)
    solution = FlowSolution.load(run.path / "artifacts" / "flow" / "0.npz")
    assert entry["source"] == "euler" and entry["converged"] is False and any("qualitative" in w for w in entry["warnings"])
    assert solution.info["cells"] > 10_000 and len(solution.slices) > 3 and len(solution.history["step"]) == 12
    ours = static_coefficients(build_aero(geometry), 2.0, 4 * DEG)
    assert solution.cn == pytest.approx(float(ours["cn"]), rel=0.3) and np.isfinite(solution.ca)
    assert not (run.path / "artifacts" / "database.json").exists(), "nothing has converged"
