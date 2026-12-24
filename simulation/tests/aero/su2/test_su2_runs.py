"""Starting, watching, stopping, resuming and judging runs, against a stand-in for SU2 with known behaviour."""

import os
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from su2_shapes import cone_cylinder, fin_set

from ember_sim.aero.su2 import Su2Case, Su2Error, Su2Options, Su2Stopped, run_su2, su2_database
from ember_sim.aero.su2 import run as run_module
from ember_sim.aero.su2.problem import prepare

G = cone_cylinder(15.0)
QUICK = Su2Options(refine=0.4)
CASE = Su2Case(0.5)


@pytest.fixture
def su2(monkeypatch, tmp_path):
    """Installs the stand-in; call it with the behaviour wanted."""
    if os.name == "nt":
        pytest.skip("the stand-in is a shell script")
    program = tmp_path / "bin" / "SU2_CFD"
    program.parent.mkdir()
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).parent / "fake_su2.py"}" "$@"\n')
    program.chmod(0o755)
    monkeypatch.setenv("EMBER_SU2", str(program))
    monkeypatch.setattr(run_module, "_POLL", 0.05)
    return lambda behaviour: monkeypatch.setenv("FAKE_SU2", behaviour)


def test_a_converged_run(su2, tmp_path):
    su2("converges")
    seen = []
    s = run_su2(G, CASE, tmp_path / "work", seen.append, options=QUICK)
    assert s.info["converged"] and s.info["warnings"] == [] and s.info["residual_drop"] > 5
    assert s.ca == pytest.approx(0.4, abs=1e-3) and s.cn == 0.0 and s.source == "su2-rans"
    assert s.ca_parts["pressure"] == pytest.approx(0.2, abs=1e-3) and s.ca_parts["base"] == pytest.approx(0.1, abs=1e-3)
    assert s.ca_parts["friction"] == pytest.approx(0.1, abs=1e-3), "of three walls, one the base, a quarter each is friction"
    assert len(s.history["ca"]) == len(s.history["residual"]) == s.info["iterations"]
    last = seen[-1]
    assert last.case == CASE and 0 < last.steps <= s.info["iterations"] and 0.0 < last.fraction < 1.0
    assert last.residual == s.history["residual"][last.steps - 1] and last.ca == s.history["ca"][last.steps - 1] and last.cn is None
    # The stand-in returns cp = x, so the picture must show the distance from the nose.
    z = s.mesh.vertices[s.mesh.faces].mean(axis=1)[:, 2]
    np.testing.assert_allclose(s.cp, G.length - z, atol=5e-3)
    assert s.point().meta["converged"] is True
    assert np.isnan(s.cl), "a body without its fins cannot say how they spin the rocket"


def test_finished_runs_are_read_back(su2, tmp_path):
    su2("converges")
    first = run_su2(G, CASE, tmp_path / "work", options=QUICK)
    su2("diverges")
    again = run_su2(G, CASE, tmp_path / "work", options=QUICK)
    assert again.ca == first.ca and again.info["iterations"] == first.info["iterations"]
    # Another mesh means another solution, and this stand-in only manages it with care.
    run_su2(G, CASE, tmp_path / "work", options=Su2Options(refine=0.4, far=12.0))
    assert json.loads((tmp_path / "work" / CASE.label / "state.json").read_text())["careful"] is True


def test_stored_meshes_belong_to_one_vehicle(tmp_path):
    """A part under a new name is looked up by it for its roughness, and another fin section is another shape."""
    rough = cone_cylinder(15.0, roughness=2e-5)
    first = prepare(rough, [CASE], tmp_path, QUICK)
    assert prepare(rough, [CASE], tmp_path, QUICK).key == first.key and len(list(tmp_path.glob("*.npz"))) == 1
    renamed = dataclasses.replace(rough, segments=[dataclasses.replace(s, name=f"my {s.name}") for s in rough.segments])
    again = prepare(renamed, [CASE], tmp_path, QUICK)
    assert again.key != first.key and [w.roughness for w in again.walls] == [w.roughness for w in first.walls] == [2e-5, 2e-5, 0.0]
    square, airfoil = (dataclasses.replace(G, fins=[fin_set(section=section)]) for section in ("square", "airfoil"))
    assert prepare(square, [CASE], tmp_path, QUICK).key != prepare(airfoil, [CASE], tmp_path, QUICK).key


def test_an_unsettled_run_is_never_called_converged(su2, tmp_path):
    su2("oscillates")
    options = Su2Options(refine=0.4, max_iterations=150)
    s = run_su2(G, CASE, tmp_path / "work", options=options)
    assert not s.info["converged"]
    assert any("limit" in w for w in s.info["warnings"]) and any("change" in w for w in s.info["warnings"])
    db = su2_database(G, [CASE], tmp_path / "work", options=options)
    assert db.points == [] and "did not converge" in db.description
    kept = su2_database(G, [CASE], tmp_path / "work", options=options, include_unconverged=True)
    assert len(kept.points) == 1 and kept.points[0].meta["converged"] is False


def test_a_residual_at_its_floor_ends_the_run_when_forces_stand_still(su2, tmp_path):
    """As in flows with shocks, where the limiter of the gradients never comes to rest."""
    su2("floors")
    s = run_su2(G, Su2Case(1.5), tmp_path / "work", options=QUICK)
    assert s.info["converged"] and s.info["warnings"] == [] and 1.5 < s.info["residual_drop"] < 2.0
    assert 400 <= s.info["iterations"] < 2500, "well before the limit of 3000"


def test_raising_the_limit_continues_an_unfinished_run(su2, tmp_path):
    su2("converges")
    short = run_su2(G, CASE, tmp_path / "work", options=Su2Options(refine=0.4, max_iterations=60))
    assert not short.info["converged"] and short.info["iterations"] == 60
    longer = run_su2(G, CASE, tmp_path / "work", options=QUICK)
    assert longer.info["converged"]
    residual = longer.history["residual"]
    assert longer.info["iterations"] > 60 and residual[60] == pytest.approx(residual[59] * 10.0**-0.1), "it went on where it had stopped"


def test_stopping_and_resuming(su2, tmp_path):
    su2("crawls")
    asked = []
    stopped = run_su2(G, CASE, tmp_path / "work", asked.append, lambda: len(asked) > 3, options=QUICK)
    assert stopped.info["stopped"] and not stopped.info["converged"] and any("again" in w for w in stopped.info["warnings"])
    n = stopped.info["iterations"]
    assert 0 < n < 150
    done = run_su2(G, CASE, tmp_path / "work", options=QUICK)
    assert done.info["converged"] and done.info["iterations"] > n
    assert (np.diff(done.history["residual"]) <= 0).all(), "no iteration was repeated"


def test_stopping_before_the_first_iteration(su2, tmp_path):
    su2("crawls")
    with pytest.raises(Su2Stopped):
        run_su2(G, CASE, tmp_path / "work", None, lambda: True, options=Su2Options(refine=0.4, far=11.0))
    assert su2_database(G, [CASE], tmp_path / "other", None, lambda: True, options=QUICK).points == []


def test_a_diverging_run_is_repeated_with_care(su2, tmp_path):
    su2("diverges")
    s = run_su2(G, CASE, tmp_path / "work", options=QUICK)
    assert s.info["converged"] and "careful" in " ".join(s.info["warnings"])
    su2("breaks")
    with pytest.raises(Su2Error, match="NaN"):
        run_su2(G, Su2Case(0.6), tmp_path / "work", options=QUICK)


def test_a_sweep_starts_each_case_from_its_neighbour(su2, tmp_path):
    su2("converges")
    cases = [Su2Case(0.8), Su2Case(0.5), Su2Case(0.5, altitude=2000.0)]
    seen = []
    db = su2_database(G, cases, tmp_path / "work", options=QUICK, on_solution=seen.append)
    assert [p.mach for p in db.points] == [0.8, 0.5, 0.5] and db.points[2].altitude == 2000.0, "in the order asked for"
    assert db.matches(G) and len(seen) == 3 and all(p.source == "su2-rans" for p in db.points)
    meshes = list((tmp_path / "work").glob("mesh-*.su2"))
    assert len(meshes) == 1, "one mesh for the whole sweep"
    first, second = (tmp_path / "work" / Su2Case(m).label / "case.cfg" for m in (0.5, 0.8))
    assert "RESTART_SOL= NO" in first.read_text() and "RESTART_SOL= YES" in second.read_text()


def test_an_unsuitable_start_is_refused(su2, tmp_path):
    su2("converges")
    run_su2(G, CASE, tmp_path / "work", options=QUICK)
    solved = tmp_path / "work" / CASE.label
    with pytest.raises(ValueError, match="another mesh"):
        run_su2(G, CASE, tmp_path / "elsewhere", options=Su2Options(refine=0.5), start_from=solved)
    with pytest.raises(ValueError, match="turbulence model"):
        run_su2(G, Su2Case(0.5, turbulence="sa"), tmp_path / "work", options=QUICK, start_from=solved)


def test_one_failure_does_not_end_a_sweep(su2, tmp_path, monkeypatch):
    su2("converges")
    config = run_module.su2_config
    monkeypatch.setattr(run_module, "su2_config", lambda case, *a, **kw: config(case, *a, **kw) if case.mach < 0.7 else "RESTART_SOL= NO\n")
    db = su2_database(G, [Su2Case(0.5), Su2Case(0.8)], tmp_path / "work", options=QUICK)
    assert [p.mach for p in db.points] == [0.5] and "failed" in db.description
