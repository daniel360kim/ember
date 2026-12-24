"""Jobs as real child processes; see toy_jobs.py for what they do. Nothing may depend on whether the process was started for the job or waited for it."""

import os
import platform
import subprocess
import sys

import pytest
from studio_support import alive, until

from ember_sim import jobs
from ember_sim.runs import FINAL, RunStore
from ember_sim.studio import processes
from ember_sim.studio.processes import JobConflict, JobRunner


@pytest.fixture
def store(workspace):
    return RunStore(workspace.root / "runs")


@pytest.fixture(params=["new", "waiting"])
def runner(request, store, workspace):
    runner = JobRunner(store, cwd=workspace.root, max_heavy=1)
    if request.param == "waiting":
        wait_for_spare(runner)
    yield runner
    runner.close(patience=1)


def wait_for_spare(runner):
    """Have a process that waits; returns its id."""
    runner.cwd.mkdir(parents=True, exist_ok=True)
    runner.expect()
    return until(lambda: runner.spare.pid)


def new_run(store, name, kind="flight", **config):
    return jobs.create_job(store, kind, {"name": name, "vehicle": "v.yaml", **config})


def ended(run):
    return until(lambda: run.info["status"] in FINAL and run.info)


def test_success(runner, store):
    run = new_run(store, "succeed")
    runner.submit(run)
    info = ended(run)
    assert info["status"] == "done" and info["summary"] == {"apogee": 123.0}
    assert info["pid"] != os.getpid() and info["host"] == platform.node()
    assert (run.path / "artifacts" / "output.txt").read_text() == "hello from the job\n"


def test_failure_keeps_the_error_the_job_recorded(runner, store):
    run = new_run(store, "fail")
    runner.submit(run)
    assert ended(run)["status"] == "failed"
    runner.close()  # once the runner has seen the process end
    assert run.info["error"] == "the motor did not light"


def test_a_job_that_dies_silently_is_marked_failed_with_its_last_output(runner, store):
    run = new_run(store, "crash")
    runner.submit(run)
    info = ended(run)
    assert info["status"] == "failed"
    assert "last words" in info["error"]
    assert os.name == "nt" or "signal 9" in info["error"] and "memory" in info["error"]      # Windows knows no signals, only exit codes
    assert run.messages()[-1]["level"] == "error"


def test_stop_is_polite_first(runner, store):
    run = new_run(store, "wait")
    runner.submit(run)
    until(lambda: run.info["status"] == "running")
    runner.stop(run)
    info = ended(run)
    assert info["status"] == "stopped" and info["summary"] == {"finished": "cleanly"}
    with pytest.raises(JobConflict, match="already ended"):
        runner.stop(run)


@pytest.mark.skipif(not os.path.exists("/proc"), reason="looks at /proc")
def test_second_stop_ends_the_job_and_its_children(runner, store):
    run = new_run(store, "ignore_stop")
    runner.submit(run)
    child = until(lambda: run.info.get("child"))
    runner.stop(run)
    assert run.info["status"] == "stopping" and alive(run.info["pid"])
    runner.stop(run)
    assert ended(run)["status"] == "stopped"
    until(lambda: not alive(child))


def test_heavy_jobs_take_turns_and_single_flights_do_not_wait(runner, store):
    first, second, third = (new_run(store, "wait", "train") for _ in range(3))
    for run in (first, second, third):
        runner.submit(run)
    until(lambda: first.info["status"] == "running")
    assert second.info["status"] == "queued" and "waiting" in second.info["progress_text"]

    flight = new_run(store, "succeed")
    runner.submit(flight)
    assert ended(flight)["status"] == "done" and second.info["status"] == "queued"

    runner.stop(second)  # gives up its place without ever starting
    assert second.info["status"] == "stopped" and not (second.path / "artifacts").exists()
    runner.stop(first)
    until(lambda: third.info["status"] == "running")
    assert "waiting" not in third.info["progress_text"]


def test_closing_ends_every_job(store, workspace):
    runner = JobRunner(store, cwd=workspace.root, max_heavy=1)
    polite, stubborn, waiting = new_run(store, "wait"), new_run(store, "ignore_stop", "train"), new_run(store, "wait", "train")
    for run in (polite, stubborn, waiting):
        runner.submit(run)
    until(lambda: polite.info["status"] == "running" and stubborn.info.get("child"))
    runner.close(patience=1)
    assert [run.info["status"] for run in (polite, stubborn, waiting)] == ["stopped"] * 3
    assert polite.info["summary"] == {"finished": "cleanly"}
    with pytest.raises(JobConflict):
        runner.submit(new_run(store, "succeed"))


def test_jobs_started_elsewhere_are_asked_but_never_killed(runner, store, monkeypatch):
    run = new_run(store, "from a terminal")
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        run.start()
        run.update(pid=process.pid, host=platform.node())
        runner.stop(run)
        assert run.should_stop() and run.info["status"] == "stopping"
        with pytest.raises(JobConflict, match=f"process {process.pid}"):
            runner.stop(run)
        runner.sweep({run.id: run.info})
        assert process.poll() is None and run.info["status"] == "stopping"
    finally:
        process.kill()
        process.wait()
    runner.stop(run)  # nobody is left to end the run, so the server does
    assert run.info["status"] == "stopped"


def test_sweep_finds_runs_whose_process_is_gone(runner, store):
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    lost, remote, finished = (new_run(store, name) for name in ("lost", "remote", "finished"))
    for run, host in ((lost, platform.node()), (remote, "another computer"), (finished, platform.node())):
        run.start()
        run.update(pid=gone.pid, host=host)
    finished.finish({"apogee": 1.0})
    runner.sweep({run.id: run.info for run in (lost, remote, finished)})
    assert lost.info["status"] == "failed" and "process behind this run is gone" in lost.info["error"]
    assert remote.info["status"] == "running"  # cannot be judged from here
    assert finished.info["status"] == "done"


def test_a_job_that_cannot_be_started_is_marked_failed(runner, store, monkeypatch):
    monkeypatch.setattr(processes, "JOB_COMMAND", ("/no/such/program",))
    run = new_run(store, "succeed")
    runner.submit(run)
    assert run.info["status"] == "failed" and "cannot start a process for this job" in run.info["error"]
