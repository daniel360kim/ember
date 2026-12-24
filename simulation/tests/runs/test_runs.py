import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import yaml

from ember_sim.runs import RunStore, Snapshot, _git_info, _locked
from ember_sim.spec import MissionSpec


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "runs")


def test_lifecycle_and_config_round_trip(store):
    spec = MissionSpec(name="Hop test", vehicle="atlas.yaml", flights=3)
    run = store.create("flight", spec.name, spec)
    assert run.info["status"] == "queued" and "hop-test" in run.id
    run.start()
    assert run.info["pid"] == os.getpid()
    run.log(iteration=1, loss=np.float32(0.5), bad=float("nan"))
    run.message("hello")
    run.finish({"apogee": np.float64(120.0)})
    again = store.get(run.id)
    assert MissionSpec.model_validate(again.config) == spec
    assert again.info["status"] == "done" and again.info["progress"] == 1.0 and again.info["summary"] == {"apogee": 120.0}
    row = again.metrics()[0]
    assert row["loss"] == 0.5 and row["bad"] is None
    assert [r.id for r in store] == [run.id]


@pytest.mark.parametrize("vehicle, name", [("../vehicles/atlas.yaml", "atlas"), ({"name": "Atlas II", "stages": []}, "Atlas II"), (None, None)])
def test_a_run_knows_the_name_of_its_vehicle(store, vehicle, name):
    assert store.create("flight", "x", {"vehicle": vehicle}).info["vehicle"] == name
    assert store.create("flight", "x", {}).info["vehicle"] is None


@pytest.mark.parametrize("name", ["Hüpfer \U0001f680 #1: 5 m/s", "yes", "1e3", "- 'quoted' \"twice\"", " two\nlines\t"])
def test_configurations_are_ordinary_yaml(store, name):
    """Other programs read them, too, with parsers other than ours."""
    config = {"name": name, "gain": 1e-05, "off": None, "nested": {"list": [1, 2.5, "x", True, []]}}
    run = store.create("flight", name, config)
    assert yaml.load((run.path / "config.yaml").read_text(encoding="utf-8"), Loader=yaml.SafeLoader) == config == run.config


def test_a_run_is_made_without_loading_torch(tmp_path):
    """A flight from the command line says at once where its results will be."""
    program = f"""
import sys
from ember_sim.runs import RunStore
run = RunStore({str(tmp_path)!r}).create("flight", "hop", {{}})
assert "torch" not in sys.modules
import torch
assert run.info["versions"]["torch"] == torch.__version__
"""
    subprocess.run([sys.executable, "-c", program], check=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})


def test_source_version_is_what_git_says(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))     # the folder for tests may itself be in a repository

    def git(*args):
        identity = ["-c", "user.name=x", "-c", "user.email=x", "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", *identity, *args], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()

    assert _git_info(tmp_path) == {}, "not a repository"
    git("init")
    (tmp_path / "plant.py").write_text("g = 9.81")
    git("add", ".")
    git("commit", "-m", "one")
    (tmp_path / "notes.txt").touch()        # a file that git does not know changes nothing
    assert _git_info(tmp_path) == {"commit": git("rev-parse", "HEAD"), "branch": "main", "dirty": False}
    (tmp_path / "plant.py").write_text("g = 1.62")
    assert _git_info(tmp_path)["dirty"]


def test_reader_ignores_a_line_still_being_written(store):
    run = store.create("train", "x", {})
    run.log(iteration=0)
    with open(run.path / "metrics.jsonl", "a") as f:
        f.write('{"iteration": 1, "lo')
    assert [m["iteration"] for m in run.metrics()] == [0]


def test_a_lock_left_by_a_killed_process_is_taken_over_by_one_writer_at_a_time(tmp_path):
    path, inside, most = tmp_path / "run.json", [], []
    (tmp_path / ".run.json.lock").touch()

    def write():
        with _locked(path, patience=0.5):
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.03)
            inside.pop()

    writers = [threading.Thread(target=write) for _ in range(3)]
    for w in writers:
        w.start()
    for w in writers:
        w.join()
    assert most == [1, 1, 1] and not list(tmp_path.iterdir())


def test_cooperative_stop(store):
    run = store.create("train", "x", {})
    run.start()
    run.progress(0.4, "iteration 40 of 100")
    assert not run.should_stop()
    store.get(run.id).request_stop()
    assert run.should_stop() and run.info["status"] == "stopping"
    run.progress(0.9, "flying the result")
    with pytest.raises(ValueError, match="stop it first"):
        store.delete(run.id)
    run.finish()
    assert (run.info["status"], run.info["progress"], run.info["progress_text"]) == ("stopped", 0.4, "flying the result"), "how far it got, not how far the job is through"
    store.delete(run.id)
    assert list(store) == []


@pytest.mark.parametrize("bad", ["../secrets", "..", "", "a/b", "/etc", ".hidden", "x" * 200])
def test_run_ids_cannot_escape_the_store(store, bad):
    store.root.mkdir(parents=True)
    (store.root.parent / "secrets").mkdir()
    (store.root.parent / "secrets" / "run.json").write_text(json.dumps({"status": "done"}))
    with pytest.raises(KeyError):
        store.get(bad)
    with pytest.raises(KeyError):
        store.delete(bad)


def test_snapshot_round_trip(tmp_path):
    t, n = 5, 3
    snap = Snapshot(np.arange(t) * 0.1, np.random.rand(t, n, 3), np.random.rand(t, n, 4), np.zeros((t, n, 2)), np.ones((t, n)),
                    np.ones((t, n), bool), np.array([0, 1, 2]), {"tilt": np.random.rand(t, n)}, {"iteration": 7})
    snap.save(tmp_path / "s.npz")
    back = Snapshot.load(tmp_path / "s.npz")
    np.testing.assert_allclose(back.position, snap.position, rtol=1e-6)
    np.testing.assert_allclose(back.channels["tilt"], snap.channels["tilt"], rtol=1e-6)
    assert back.meta["iteration"] == 7 and back.outcome.tolist() == [0, 1, 2]
