import json
import os
import threading
import time

import numpy as np
import pytest

from ember_sim.runs import RunStore, Snapshot, _locked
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
    assert again.info["status"] == "done" and again.info["summary"] == {"apogee": 120.0}
    row = again.metrics()[0]
    assert row["loss"] == 0.5 and row["bad"] is None
    assert [r.id for r in store] == [run.id]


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
    assert not run.should_stop()
    store.get(run.id).request_stop()
    assert run.should_stop() and run.info["status"] == "stopping"
    with pytest.raises(ValueError, match="stop it first"):
        store.delete(run.id)
    run.finish()
    assert run.info["status"] == "stopped"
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
