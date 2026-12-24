import os
import subprocess
import sys

import pytest

from ember_sim.studio import threads


def test_heavy_jobs_do_not_inherit_the_limit(monkeypatch):
    monkeypatch.setattr(threads, "_ours", set())
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    threads.use_one_core()
    assert (os.environ["OMP_NUM_THREADS"], os.environ["OPENBLAS_NUM_THREADS"]) == ("1", "3")
    env = threads.environment_for_jobs(heavy=True)
    assert "OMP_NUM_THREADS" not in env and env["OPENBLAS_NUM_THREADS"] == "3" and env["PATH"] == os.environ["PATH"]
    threads.use_all_cores()
    assert "OMP_NUM_THREADS" not in os.environ and os.environ["OPENBLAS_NUM_THREADS"] == "3"


@pytest.mark.parametrize("users, one", [({}, "1"), ({"OMP_NUM_THREADS": "2"}, "2")])
def test_a_single_flight_gets_one_core_unless_the_user_decided(monkeypatch, users, one):
    monkeypatch.setattr(threads, "_ours", set())
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in users.items():
        monkeypatch.setenv(name, value)
    env = threads.environment_for_jobs(heavy=False)
    assert env["OMP_NUM_THREADS"] == one and env["OPENBLAS_NUM_THREADS"] == "1"
    assert set(users) == {name for name in os.environ if name.endswith("NUM_THREADS")}, "this process keeps its own"


@pytest.mark.skipif(os.cpu_count() == 1, reason="one core is all there is")
@pytest.mark.parametrize("flights", [1, 11])
def test_only_a_batch_from_the_command_line_takes_all_cores(tmp_path, flights):
    program = f"""
import sys, types
job = types.ModuleType("job")
def fly(run):
    import torch
    return {{"threads": torch.get_num_threads()}}
job.fly = fly
sys.modules["job"] = job
from ember_sim import jobs
jobs.JOBS["flight"] = jobs.JOBS["flight"][0], "job:fly"
from ember_sim.cli import main
sys.exit(main(["fly", {str(tmp_path / "hop.yaml")!r}, "--runs", {str(tmp_path / "runs")!r}]))
"""
    (tmp_path / "hop.yaml").write_text(f"vehicle: {{name: x, stages: [{{body: [{{type: body_tube, length: 1, diameter: 0.1}}]}}]}}\nflights: {flights}\n")
    env = {k: v for k, v in os.environ.items() if not k.endswith("NUM_THREADS")} | {"PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run([sys.executable, "-c", program], env=env, check=True, capture_output=True, text=True, timeout=120).stdout
    name, count = out.split()[-2:]
    assert name == "threads" and (int(count) > 1) == (flights > 10)


def test_the_limit_comes_before_the_libraries_that_read_it():
    program = "import sys; from ember_sim.studio.threads import use_one_core; use_one_core(); assert not {'numpy', 'torch'} & set(sys.modules)"
    env = {k: v for k, v in os.environ.items() if not k.endswith("NUM_THREADS")} | {"PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run([sys.executable, "-c", program + "; import torch; assert torch.get_num_threads() == 1"], env=env, check=True, timeout=120)
