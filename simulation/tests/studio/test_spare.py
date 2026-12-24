"""The process that is kept ahead of the next job. That jobs behave the same in it is checked in test_processes.py."""

import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
from studio_support import alive, until
from test_processes import ended, new_run, store, wait_for_spare  # noqa: F401 - a fixture

from ember_sim.runs import RunStore
from ember_sim.sim.result import Flight
from ember_sim.studio import processes, spare
from ember_sim.studio.processes import JobRunner

pytestmark = pytest.mark.skipif(not os.path.exists("/proc"), reason="looks at /proc")


@pytest.fixture
def runner(store, workspace):  # noqa: F811
    runner = JobRunner(store, cwd=workspace.root)
    yield runner
    runner.close(patience=1)


def test_a_waiting_process_takes_the_next_job_and_is_replaced(runner, store):  # noqa: F811
    pids = []
    for _ in range(3):
        waiting = wait_for_spare(runner)
        run = new_run(store, "succeed")
        runner.submit(run)
        assert ended(run)["pid"] == waiting and run.info["status"] == "done"
        pids.append(waiting)
    assert len(set(pids)) == 3, "every job has a process of its own"


@pytest.mark.parametrize("patience, meanwhile", [(60.0, False), (0.0, True)])
def test_the_next_process_does_not_compete_with_a_flight(runner, store, monkeypatch, patience, meanwhile):  # noqa: F811
    """It comes after the flight, but does not wait for the end of one that takes long."""
    monkeypatch.setattr(processes, "FLYING", patience)
    monkeypatch.setattr(processes, "DRAWING", 0.0)
    wait_for_spare(runner)
    run = new_run(store, "wait")
    runner.submit(run)
    until(lambda: run.info["progress"])  # which takes longer than to start another process
    if meanwhile:
        until(lambda: runner.spare.pid)
    assert bool(runner.spare.pid) == meanwhile
    runner.stop(run)
    until(lambda: runner.spare.pid)


def test_a_job_finds_the_same_surroundings_in_it(runner, store, monkeypatch):  # noqa: F811
    monkeypatch.setenv("TOY_GREETING", "loading")
    monkeypatch.setenv("ODD VALUE", "a=b\nc\udcff")
    reports, outputs = [], []
    for waits in (False, True):
        if waits:
            wait_for_spare(runner)
        run = new_run(store, "look_around")
        runner.submit(run)
        reports.append(ended(run)["summary"])
        outputs.append((run.path / "artifacts" / "output.txt").read_text())
    assert reports[0] == reports[1] and reports[1]["session"] and reports[1]["input"] == ""
    assert sorted(outputs[0].split("\n")) == sorted(outputs[1].split("\n")) and outputs[1].startswith("loading\n"), "from its first line on"
    assert "from a child" in outputs[1] and "to stderr" in outputs[1]


@pytest.mark.parametrize("change", ["environment", "code", "command"])
def test_a_process_that_is_out_of_date_is_not_used(runner, store, workspace, monkeypatch, change):  # noqa: F811
    monkeypatch.setattr(spare, "SOURCES", workspace.root)
    source = workspace.root / "dynamics" / "plant.py"
    source.parent.mkdir(parents=True)
    source.write_text("g = 9.81")
    old = wait_for_spare(runner)
    if change == "environment":
        monkeypatch.setenv("EMBER_MOTOR_PATH", "/other/motors")
    elif change == "code":
        source.write_text("g = 1.62")
    else:
        monkeypatch.setattr(processes, "JOB_COMMAND", (*processes.JOB_COMMAND[:1], "-u", *processes.JOB_COMMAND[1:]))
    run = new_run(store, "look_around")
    runner.submit(run)
    info = ended(run)
    assert info["status"] == "done" and info["pid"] != old
    assert info["summary"]["env"]["EMBER_MOTOR_PATH"] == os.environ["EMBER_MOTOR_PATH"]
    until(lambda: not alive(old))
    assert until(lambda: runner.spare.pid) != old


def test_a_process_that_died_waiting_is_not_missed(runner, store):  # noqa: F811
    os.kill(wait_for_spare(runner), signal.SIGKILL)
    run = new_run(store, "succeed")
    runner.submit(run)
    assert ended(run)["status"] == "done"


def test_a_process_that_dies_with_its_job_leaves_its_last_words(runner, store, monkeypatch):  # noqa: F811
    """It was told about the run before it had failed to load, so nobody could start another one instead."""
    monkeypatch.setenv("TOY_GREETING", "stay out")
    monkeypatch.setattr(spare.WaitingProcess, "poll", lambda self: self.returncode)
    waiting = wait_for_spare(runner)
    until(lambda: not alive(waiting))
    monkeypatch.setattr(spare.WaitingProcess, "give", lambda self, run, output: None)
    run = new_run(store, "succeed")
    runner.submit(run)
    info = ended(run)
    assert info["status"] == "failed" and "exit code 3" in info["error"] and "stay out" in info["error"]


def test_none_waits_without_a_reason(runner, store, monkeypatch):  # noqa: F811
    monkeypatch.setattr(spare, "_free_memory", lambda: 1e9)
    runner.cwd.mkdir()
    runner.spare.prepare(runner._recipe(heavy=False))
    assert runner.spare.pid is None, "memory is short"
    monkeypatch.undo()

    waiting = wait_for_spare(runner)
    runner.sweep({})
    assert runner.spare.pid == waiting
    later = time.monotonic() + processes.IDLE + 1.0
    monkeypatch.setattr(spare.time, "monotonic", lambda: later)
    runner.sweep({})
    assert runner.spare.pid is None and not alive(waiting), "nobody has flown for ten minutes"
    assert wait_for_spare(runner), "but now somebody is about to"


def test_only_after_a_flight_another_one_is_expected(runner, store, monkeypatch):  # noqa: F811
    """It would take half a gigabyte from a night of training."""
    monkeypatch.setattr(processes, "DRAWING", 0.0)
    training, flight = new_run(store, "succeed", "train"), new_run(store, "succeed")
    runner.submit(training)
    ended(training)
    time.sleep(0.3)
    assert runner.spare.pid is None
    runner.submit(flight)
    until(lambda: runner.spare.pid)


def test_a_process_that_has_ended_is_left_alone(runner, monkeypatch):
    """Its number may belong to somebody else by now."""
    waiting = wait_for_spare(runner)
    os.kill(waiting, signal.SIGKILL)
    until(lambda: not alive(waiting))
    monkeypatch.setattr(spare, "signal_group", lambda process, how: pytest.fail("it was signalled"))
    runner.spare.retire(-1.0)
    assert runner.spare.pid is None


def test_it_ends_with_the_server(runner, store):  # noqa: F811
    waiting = wait_for_spare(runner)
    runner.close()
    assert not alive(waiting) and runner.spare.pid is None
    runner.expect()
    time.sleep(0.2)
    assert runner.spare.pid is None


def test_it_ends_when_the_server_is_killed(tmp_path):
    """Nothing is left to end it then."""
    program = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {os.path.dirname(__file__)!r})
from ember_sim.runs import RunStore
from ember_sim.studio import processes
processes.JOB_COMMAND = (sys.executable, {os.path.join(os.path.dirname(__file__), "toy_jobs.py")!r})
runner = processes.JobRunner(RunStore({str(tmp_path / "runs")!r}), cwd=Path({str(tmp_path)!r}))
runner.expect()
while not runner.spare.pid:
    time.sleep(0.01)
print(runner.spare.pid, flush=True)
time.sleep(60)
"""
    server = subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE, text=True)
    waiting = int(server.stdout.readline())
    assert alive(waiting)
    server.kill()
    server.communicate()
    until(lambda: not alive(waiting))


@pytest.mark.slow
def test_a_flight_is_the_same_in_a_process_that_waited(tmp_path, root, monkeypatch):
    """To the last bit, although it has flown something else before."""
    from ember_sim import jobs
    from ember_sim.studio.configs import load_job
    from ember_sim.studio.loops import fly

    monkeypatch.delenv("EMBER_RUNS", raising=False)
    runner = JobRunner(RunStore(tmp_path / "runs"), cwd=tmp_path)
    spec = load_job("flight", root / "configs" / "missions" / "atlas-hop.yaml", ["simulation.stop=apogee"])
    fly(spec, runner.store)     # its native code would otherwise come in the middle of the first flight
    flights = []
    try:
        for waits in (False, True):
            waiting = wait_for_spare(runner) if waits else None
            run = jobs.create_job(runner.store, "flight", spec)
            runner.submit(run)
            info = until(lambda: run.info["status"] in ("done", "failed") and run.info, timeout=120)  # noqa: B023
            assert info["status"] == "done", info["error"]
            assert waiting in (None, info["pid"])
            flights.append(Flight.load(run.path / "artifacts" / "flights" / "0.npz"))
            assert json.loads((run.path / "artifacts" / "flights.json").read_text())["saved"] == [0]
            runner.spare.retire(-1.0)
    finally:
        runner.close(patience=1)
    new, waited = flights
    assert new.summary == waited.summary and new.data.keys() == waited.data.keys()
    for name in new.data:
        np.testing.assert_array_equal(new.data[name], waited.data[name])
