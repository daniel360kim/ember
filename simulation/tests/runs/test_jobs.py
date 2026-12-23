import subprocess
import sys

import pytest

from ember_sim import jobs
from ember_sim.runs import RunStore


@pytest.fixture
def toy(monkeypatch, tmp_path):
    mod = tmp_path / "toy_job.py"
    mod.write_text("def ok(run):\n    run.log(iteration=0, x=1)\n    return {'answer': 42}\ndef bad(run):\n    raise RuntimeError('motor not found')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    schema = jobs.JOBS["flight"][0]
    monkeypatch.setitem(jobs.JOBS, "ok", (schema, "toy_job:ok"))
    monkeypatch.setitem(jobs.JOBS, "bad", (schema, "toy_job:bad"))
    return RunStore(tmp_path / "runs")


def test_execute_records_success_and_failure(toy):
    run = jobs.create_job(toy, "ok", {"name": "n", "vehicle": "v.yaml"})
    assert jobs.execute(run) == {"answer": 42}
    assert run.info["status"] == "done" and run.info["summary"]["answer"] == 42
    run = jobs.create_job(toy, "bad", {"name": "n", "vehicle": "v.yaml"})
    with pytest.raises(RuntimeError):
        jobs.execute(run)
    assert run.info["status"] == "failed" and run.info["error"] == "motor not found"
    assert "toy_job.py" in (run.path / "artifacts" / "traceback.txt").read_text()


def test_configuration_errors_surface_before_a_run_exists(toy):
    with pytest.raises(ValueError, match="flights"):
        jobs.create_job(toy, "flight", {"vehicle": "v.yaml", "flights": 0})
    with pytest.raises(ValueError, match="unknown job kind"):
        jobs.create_job(toy, "nope", {})
    assert list(toy) == []


def test_module_entry_point_reports_usage():
    r = subprocess.run([sys.executable, "-m", "ember_sim.jobs"], capture_output=True, text=True, env={"PYTHONPATH": "src", "PATH": ""})
    assert r.returncode == 2 and "usage" in r.stderr
