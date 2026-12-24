import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from ember_sim import cli, jobs
from ember_sim.runs import RunStore
from ember_sim.studio import tools

TESTS = Path(__file__).parent
VEHICLE = {
    "name": "Hopper",
    "stages": [{
        "body": [{"type": "nose_cone", "length": 0.1, "diameter": 0.05}, {"type": "body_tube", "length": 0.4, "diameter": 0.05}],
        "parts": [{"type": "fin_set"}],
        "motors": [{"motor": "Estes F15"}],
    }],
}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A working directory with a mission in it, and jobs that do nothing much."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBER_RUNS", "")
    monkeypatch.setenv("EMBER_MOTOR_PATH", "")
    monkeypatch.syspath_prepend(str(TESTS / "studio"))
    monkeypatch.setattr(jobs, "JOBS", dict(jobs.JOBS))
    import toy_jobs

    toy_jobs.register()
    (tmp_path / "hopper.yaml").write_text(yaml.safe_dump(VEHICLE))
    (tmp_path / "hop.yaml").write_text("name: succeed\nvehicle: hopper.yaml\n")
    return tmp_path


@pytest.fixture
def ember(capfd):
    """Runs a command in this process; returns exit code, output and errors."""

    def run(*args):
        code = cli.main([str(a) for a in args])
        out, err = capfd.readouterr()
        return code, out, err

    return run


def start(folder, *args, **kw):
    """The same command as a process of its own, with the toy jobs."""
    program = "import sys, toy_jobs; toy_jobs.register(); from ember_sim.cli import main; sys.exit(main())"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(TESTS.parent / "src"), str(TESTS / "studio")])}
    kw = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True, **kw}
    return subprocess.Popen([sys.executable, "-c", program, *map(str, args)], cwd=folder, env=env, **kw)


def only_run(folder):
    """The one run in the folder, once there is one."""
    end = time.monotonic() + 30
    while time.monotonic() < end:
        if runs := list(RunStore(folder / "runs")):
            return runs[0]
        time.sleep(0.05)
    raise AssertionError("no run appeared")


def wait_until(condition):
    end = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


# --- jobs ----------------------------------------------------------------------------------


def test_a_job_from_file_to_summary(ember, folder):
    code, out, err = ember("fly", "hop.yaml", "--set", "flights=3", "--set", "vehicle.stages.0.body.1.length=0.5")
    assert code == 0
    run = only_run(folder)
    assert out.startswith(f"{run.id}\n{run.path}\n") and "apogee  123" in out
    assert "three iterations" in err  # what the job had to say
    config = run.config
    assert config["flights"] == 3 and config["vehicle"]["stages"][0]["body"][1]["length"] == 0.5
    assert run.info["host"] == platform.node() and run.info["status"] == "done"


@pytest.mark.parametrize("command", cli.JOB_COMMANDS)
def test_every_job_command_knows_its_configuration(ember, folder, command):
    code, _, err = ember(command, "hop.yaml", "--set", "vehicle=5")
    assert code == 1 and "vehicle: Input should be a valid string" in err


def test_mistakes_are_explained_without_a_traceback(ember, folder):
    code, out, err = ember("fly", "hop.yaml", "--set", "flights=0")
    assert (code, out, err) == (1, "", "ember: flights: Input should be greater than or equal to 1\n")

    (folder / "hop.yaml").write_text("name: x\nvehicle: hopper.yaml\nsimulation: {integrator: euler, dt: fast}\n")
    code, _, err = ember("fly", "hop.yaml")
    assert err.splitlines() == [
        "ember: 2 problems in the configuration", "  simulation.integrator: Input should be 'dopri5' or 'rk4'",
        "  simulation.dt: Input should be a valid number, unable to parse string as a number",
    ]
    (folder / "hopper.yaml").write_text(yaml.safe_dump({**VEHICLE, "stages": [{"body": [{"type": "body_tube", "length": -1, "diameter": 0.05}]}]}))
    _, _, err = ember("fly", "hop.yaml", "--set", "simulation={}")
    assert "hopper.yaml: stages.0.body.0.length: Input should be greater than 0" in err
    (folder / "hop.yaml").write_text("name: [x\n")
    assert "hop.yaml is not valid YAML at line 2" in ember("fly", "hop.yaml")[2]
    assert "cannot read nope.yaml" in ember("fly", "nope.yaml")[2]
    assert not (folder / "runs").exists()


def test_a_failing_job_says_why(ember, folder):
    code, out, _ = ember("train", "hop.yaml", "--set", "name=fail")
    assert code == 1 and "failed: the motor did not light" in out and "traceback.txt" in out


def test_results_with_parts_become_tables(capsys, tmp_path):
    summary = {"flights": 200, "controllers": {"pid": {"tilt": 0.0512345, "success": 0.97}, "lqr": {"tilt": 0.03, "success": None}}, "gains": {"kp": 0.8}}
    run = RunStore(tmp_path).create("evaluate", "x", {})
    run.finish(summary)
    cli._print_result(run, run.info)
    assert capsys.readouterr().out.splitlines() == [
        "flights  200", "", "controllers", "     tilt     success", "pid  0.05123  0.97", "lqr  0.03", "", "gains", "kp  0.8",
    ]


def test_numbers_of_a_flight_carry_units_and_angles_are_in_degrees(capsys, tmp_path):
    summary = {"landed_rate": 0.95, "held_within_deg": 45.0, "outcomes": {"landed": 19, "lost_control": 1},
               "spread": {"max_tilt": {"p50": math.radians(3), "p95": math.radians(8)}, "apogee": {"p50": 93.0, "p95": 99.0}},
               "nominal": {"outcome": "landed", "apogee": 95.5, "max_tilt": math.radians(2.5)},
               "contenders": {"PID": {"held_rate": 0.5, "tilt_max_deg": 4.0}}}
    run = RunStore(tmp_path).create("flight", "x", {})
    run.finish(summary)
    cli._print_result(run, run.info)
    assert capsys.readouterr().out.splitlines() == [
        "lands safely  95  %", "held within   45  deg", "",
        "outcomes", "landed        19", "lost_control  1", "",
        "all flights: the median, and the range from 5 % to 95 % that holds nine out of ten", "          median  95 %", "max_tilt  3       8     deg",
        "apogee    93      99    m", "",
        "nominal flight", "outcome   landed", "apogee    95.5    m", "max_tilt  2.5     deg", "",
        "contenders, medians of their flights", "     held %  tilt_max_deg", "PID  50      4",
    ]


def test_what_a_calibration_has_found_carries_units(capsys, tmp_path):
    summary = {"parameters": {"thrust_scale": {"value": 0.95, "deviation": 0.02, "unit": "x"}, "gimbal_bias.x": {"value": math.radians(0.5), "deviation": math.radians(0.1), "unit": "rad"}},
               "misfit": {"altitude": {"before": 41.0, "after": 0.4, "unit": "m"}},
               "dispersions": {"thrust_scale": {"distribution": "fixed", "low": 0.95}},
               "apogee": {"recorded": 577.5, "after": 577.9, "flown": 591.8}}
    run = RunStore(tmp_path).create("calibrate", "x", {})
    run.finish(summary)
    cli._print_result(run, run.info)
    assert capsys.readouterr().out.splitlines() == [
        "", "parameters", "               value  deviation", "thrust_scale   0.95   0.02", "gimbal_bias.x  0.5    0.1        deg", "",
        "misfit", "          before  after", "altitude  41      0.4    m", "",
        "apogee", "recorded  577.5  m", "after     577.9  m", "flown     591.8  m",
    ]


@pytest.mark.skipif(os.name == "nt", reason="signals")
def test_ctrl_c_finishes_cleanly_and_the_second_ends_the_job(folder):
    process = start(folder, "fly", "hop.yaml", "--set", "name=wait")
    run = only_run(folder)
    wait_until(lambda: run.info["status"] == "running")
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=30)
    assert process.returncode == cli.INTERRUPTED and "Ctrl-C again" in err
    assert run.info["status"] == "stopped" and "finished  cleanly" in out and "stopped before the end" in out
    RunStore(folder / "runs").delete(run.id)

    process = start(folder, "fly", "hop.yaml", "--set", "name=forever")
    run = only_run(folder)
    wait_until(lambda: run.info["progress"] == 0.1)
    process.send_signal(signal.SIGINT)
    wait_until(run.should_stop)
    assert process.poll() is None
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=30)
    assert process.returncode == cli.INTERRUPTED and "Traceback" not in err
    assert run.info["status"] == "failed" and "failed: KeyboardInterrupt" in out


@pytest.mark.skipif(os.name == "nt", reason="signals")
def test_nohup_is_respected(folder):
    process = start(folder, "fly", "hop.yaml", "--set", "name=wait", preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
    run = only_run(folder)
    wait_until(lambda: run.info["progress"] == 0.5)
    process.send_signal(signal.SIGHUP)
    time.sleep(0.3)
    assert process.poll() is None and not run.should_stop()
    process.send_signal(signal.SIGINT)
    process.communicate(timeout=30)


@pytest.mark.skipif(os.name == "nt", reason="needs a pseudo-terminal")
def test_progress_line(folder):
    import pty

    ours, theirs = pty.openpty()
    process = start(folder, "fly", "hop.yaml", "--set", "name=wait", stderr=theirs)
    os.close(theirs)
    run = only_run(folder)
    wait_until(lambda: run.info["progress"] == 0.5)
    seen = b""
    while b"working" not in seen:
        seen += os.read(ours, 1000)
    process.send_signal(signal.SIGTERM)  # treated like Ctrl-C
    process.communicate(timeout=30)
    os.close(ours)
    assert b"\r 50%  working  " in seen and b" left" in seen
    assert run.info["status"] == "stopped"


def test_progress_line_shows_the_latest_metrics():
    line = cli.progress_line({"progress": 0.25, "progress_text": "iteration 50/200"}, {"wall_time": 3.0, "loss": 0.0123456, "note": "x", "bad": None}, 30.0)
    assert line == " 25%  iteration 50/200  loss 0.01235  1:30 left"
    assert cli.progress_line({"progress": 0.0}, {}, 1.0) == "  0%"


# --- runs ----------------------------------------------------------------------------------


@pytest.fixture
def store(folder):
    return RunStore(folder / "runs")


def test_runs_list_and_show(ember, store):
    assert "no runs in" in ember("runs", "list")[1]
    hop, policy = store.create("flight", "Hop", {"vehicle": {"name": "Atlas"}}), store.create("train", "Policy", {})
    hop.message("off we go")
    hop.finish({"apogee": 120.5})
    out = ember("runs", "list")[1].splitlines()
    assert len(out) == 3 and out[0].split() == ["id", "kind", "name", "vehicle", "status", "progress", "created"]
    assert out[2].split()[1:5] == ["flight", "Hop", "Atlas", "done"]
    assert ember("runs", "list", "--kind", "train")[1].count("\n") == 2 and ember("runs", "list", "-n", "1")[1].count("\n") == 2

    code, out, _ = ember("runs", "show", hop.id[-4:])  # the random end of an id is enough
    assert code == 0 and "off we go" in out and "apogee  120.5" in out and str(hop.path) in out
    code, _, err = ember("runs", "show", "20")
    assert code == 1 and hop.id in err and policy.id in err
    assert "no run 'nope'" in ember("runs", "show", "nope")[2]


def test_runs_stop_and_delete(ember, store):
    run = store.create("train", "x", {})
    run.start()
    assert "still running" in ember("runs", "delete", run.id, "--yes")[2]
    assert ember("runs", "stop", run.id)[0] == 0 and run.should_stop() and run.info["status"] == "stopping"
    run.update(pid=2**22 + 1, host=platform.node())
    assert "no longer running" in ember("runs", "stop", run.id)[1] and run.info["status"] == "stopped"
    assert ember("runs", "stop", run.id)[0] == 1
    assert "--yes" in ember("runs", "delete", run.id)[2] and run.path.exists()  # nobody there to ask
    assert ember("runs", "delete", run.id, "--yes")[0] == 0 and not run.path.exists()


def test_runs_folder_can_be_chosen(ember, folder):
    elsewhere = RunStore(folder / "elsewhere")
    run = elsewhere.create("flight", "x", {})
    assert run.id in ember("runs", "list", "--runs", folder / "elsewhere")[1]


# --- vehicles --------------------------------------------------------------------------------


def test_vehicle_info(ember, folder):
    code, out, _ = ember("vehicle", "info", "hopper.yaml")
    assert code == 0 and "length              0.5 m" in out and "main   Estes F15  F" in out and "calibres" in out and "uncertain by about 0." in out
    code, _, err = ember("vehicle", "info", "hop.yaml")
    assert code == 1 and "not a vehicle file" in err


def test_vehicle_info_says_which_mass_flights_use(ember, folder):
    """The components of a rocket that was weighed do not add up to what it weighs."""
    assert "instead of the sum" not in ember("vehicle", "info", "hopper.yaml")[1]
    stage = {**VEHICLE["stages"][0], "name": "airframe", "measured": {"mass": 1.5, "cg": [0, 0, 0.2]}}
    (folder / "weighed.yaml").write_text(yaml.safe_dump({**VEHICLE, "stages": [stage]}))
    out = ember("vehicle", "info", "weighed.yaml")[1]
    assert "mass                1.6" in out and "Flights use the bench measurement of airframe instead of the sum of the parts." in out


def test_motors_of_the_workspace_are_known(ember, folder):
    for name in ("motors", "vehicles"):
        (folder / "configs" / name).mkdir(parents=True)
    (folder / "configs" / "motors" / "acme.eng").write_text("Z9 29 114 0 0.050 0.100 Acme\n0.05 20.0\n1.00 20.0\n1.05 0.0\n")
    file = folder / "configs" / "vehicles" / "hopper.yaml"
    file.write_text(yaml.safe_dump(VEHICLE).replace("Estes F15", "Acme Z9"))
    assert "main   Acme Z9" in ember("vehicle", "info", file)[1]
    assert ember("fly", "hop.yaml", "--set", f"vehicle={file}")[0] == 0
    assert "Acme Z9" in json.dumps(only_run(folder).config)


def test_vehicle_import_and_export(ember, folder):
    old = TESTS.parent / "legacy" / "configs" / "vehicles" / "atlas.yaml"
    assert ember("vehicle", "import", old)[:2] == (0, "wrote atlas.yaml\n")
    assert yaml.safe_load((folder / "atlas.yaml").read_text())["schema"] == "ember.vehicle/2"
    code, _, err = ember("vehicle", "import", old)
    assert code == 1 and "atlas.yaml exists" in err  # never overwrites

    assert ember("vehicle", "export", "hopper.yaml", "hopper.stl")[0] == 0
    (folder / "models").mkdir()
    (folder / "hopper.stl").rename(folder / "models" / "body.stl")
    assert ember("vehicle", "import", "models/body.stl", "-o", "out.yaml")[0] == 0
    assert yaml.safe_load((folder / "out.yaml").read_text())["stages"][0]["cad"]["file"] == os.path.join("models", "body.stl")
    assert ember("vehicle", "export", "hopper.yaml", "hopper.step")[0] == 0 and (folder / "hopper.step").stat().st_size > 1000
    assert "hopper.step exists" in ember("vehicle", "export", "hopper.yaml", "hopper.step")[2]
    assert "cannot write 'exe'" in ember("vehicle", "export", "hopper.yaml", "x.exe")[2]


# --- the rest --------------------------------------------------------------------------------


def test_doctor(ember, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("CXX", f'"{Path(sys.executable).as_posix()}" --no-such-option')
    code, out, _ = ember("doctor")
    assert code == 0 and sys.executable in out and "torch" in out and "gymnasium" in out and "flights and trainings many times faster" in out
    assert "compiled   does not work: " in out and " failed: " in out, "a compiler that does not compile"
    monkeypatch.setenv("CXX", "")
    monkeypatch.setenv("PATH", str(tmp_path))
    out = ember("doctor")[1]
    assert "compiled" not in out and "missing; install g++ or clang++" in out


@pytest.mark.slow
def test_native_code_pays():
    """As much as in the flights that people wait for. In one of a fraction of a second, what every flight costs anyway would hide most of it."""
    assert (said := re.fullmatch(r"works, and makes the flight of an example rocket (.*) times as fast", tools.native_code())) and float(said[1]) > 6.0


def test_without_a_command_the_choices_are_shown(ember):
    code, out, _ = ember()
    assert code == 2 and "studio" in out and "optimize" in out
    code, out, _ = ember("runs")
    assert code == 2 and "delete" in out and "studio" not in out


def test_help_is_fast_because_nothing_heavy_is_imported():
    program = "import sys, ember_sim.cli; print([m for m in ('torch', 'numpy', 'pydantic', 'fastapi') if m in sys.modules])"
    r = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(TESTS.parent / "src")})
    assert r.stdout.strip() == "[]", r.stderr


def test_the_package_is_the_command():
    r = subprocess.run([sys.executable, "-m", "ember_sim", "--help"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(TESTS.parent / "src")})
    assert r.returncode == 0 and r.stdout.startswith("usage: ember ")


def test_studio_passes_its_options_on(monkeypatch, ember, folder):
    from ember_sim.studio import server

    calls = []
    monkeypatch.setattr(server, "serve", lambda *a, **kw: calls.append((a, kw)))
    assert ember("studio", "--workspace", "w", "--port", "9000", "--no-browser", "--jobs", "3")[0] == 0
    assert calls == [((Path("w"),), {"runs": None, "host": "127.0.0.1", "port": 9000, "browser": False, "max_jobs": 3})]


def test_json_values_in_tables():
    assert [cli._number(v) for v in (1.0, 123456.0, 3, True, None, "text", [1, 2])] == ["1", "1.235e+05", "3", "true", "", "text", json.dumps([1, 2])]
