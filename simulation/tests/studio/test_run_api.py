import json
import os
import platform

import numpy as np
import pytest
import yaml
from starlette.testclient import TestClient
from studio_support import ADDRESS, until

from ember_sim import jobs
from ember_sim.aero.solution import FlowSolution
from ember_sim.runs import FINAL, RunStore, Snapshot
from ember_sim.sim.result import Flight
from ember_sim.studio import container
from ember_sim.studio.app import create_app


@pytest.fixture
def store(client, app):
    return app.state.runs


@pytest.fixture
def finished(store):
    """A run with every kind of result, written the way jobs write them."""
    run = store.create("flight", "batch", {"name": "batch"})
    run.start()
    for i in range(5):
        run.log(iteration=i)
    run.message("done")
    for n in range(2):
        flight = Flight(np.arange(3) * 0.1, {"altitude": np.arange(3.0), "speed": np.ones(3)}, [], {"apogee": 2.0 + n})
        flight.save(run.file("artifacts", "flights", f"{n}.npz"))
    run.file("artifacts", "flights.json").write_text('{"flights": [{"apogee": 2.0}, {"apogee": NaN}], "statistics": {"apogee": {"mean": 2.0}}}')
    FlowSolution("euler", 0.8, 0.0, 0.4, 0.0, 0.0).save(run.file("artifacts", "flow", "0.npz"))
    run.file("artifacts", "flow.json").write_text('[{"mach": 0.8, "alpha": 0.0}]')
    Snapshot(np.arange(2.0), np.zeros((2, 1, 3)), np.zeros((2, 1, 4)), np.zeros((2, 1, 2)), np.zeros((2, 1)), np.ones((2, 1)), np.ones(1), meta={"iteration": 10}).save(
        run.file("rollouts", "10.npz"))
    run.file("checkpoints", "best.pt").write_bytes(b"weights")
    run.file("artifacts", "plots", "report.html").write_text("<script>alert(1)</script>")
    run.finish({"apogee": 2.0})
    return run


def start(client, name, kind="flight", **config):
    r = client.post("/api/runs", json={"kind": kind, "config": {"name": name, "vehicle": "test-rocket", **config}})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def wait_for_end(client, run_id):
    return until(lambda: (info := client.get(f"/api/runs/{run_id}").json()["info"])["status"] in FINAL and info)


def test_a_run_from_start_to_deletion(client, workspace, vehicle):
    client.post("/api/vehicles", json={"spec": vehicle})
    run_id = start(client, "succeed")
    assert client.delete(f"/api/runs/{run_id}").status_code == 409
    info = wait_for_end(client, run_id)
    assert info["status"] == "done" and info["summary"] == {"apogee": 123.0}

    detail = client.get(f"/api/runs/{run_id}").json()
    assert detail["config"]["vehicle"]["name"] == "Test Rocket"  # inline: editing the file does not change the run
    assert detail["artifacts"] == ["output.txt"] and detail["checkpoints"] == [] and detail["snapshots"] == []
    again = client.post("/api/runs", json={"kind": "flight", "config": detail["config"]})
    assert again.status_code == 201

    assert client.get(f"/api/runs/{run_id}/metrics").json()["next"] == 3
    tail = client.get(f"/api/runs/{run_id}/metrics?since=2").json()
    assert [r["iteration"] for r in tail["rows"]] == [2] and tail["next"] == 3
    assert client.get(f"/api/runs/{run_id}/log").json()["rows"][0]["text"] == "three iterations"

    assert client.patch(f"/api/runs/{run_id}", json={"name": "best so far"}).json()["name"] == "best so far"
    assert client.patch(f"/api/runs/{run_id}", json={"name": ""}).status_code == 422
    assert {r["name"] for r in client.get("/api/runs").json()} == {"succeed", "best so far"}
    assert client.get("/api/runs?kind=train").json() == []

    wait_for_end(client, again.json()["id"])
    assert client.delete(f"/api/runs/{run_id}").json() == {"id": run_id}
    assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_failures_say_why(client, vehicle):
    client.post("/api/vehicles", json={"spec": vehicle})
    assert wait_for_end(client, start(client, "fail"))["error"] == "the motor did not light"
    assert "last words" in wait_for_end(client, start(client, "crash"))["error"]


def test_stopping(client, vehicle):
    client.post("/api/vehicles", json={"spec": vehicle})
    run_id = start(client, "wait")
    until(lambda: client.get(f"/api/runs/{run_id}").json()["info"]["status"] == "running")
    assert client.post(f"/api/runs/{run_id}/stop").json()["status"] in ("stopping", "stopped")
    assert wait_for_end(client, run_id)["status"] == "stopped"
    assert client.post(f"/api/runs/{run_id}/stop").status_code == 409


def test_configurations_are_checked_before_a_run_exists(client, workspace, vehicle):
    def errors(body):
        r = client.post("/api/runs", json=body)
        assert r.status_code == 422
        return [e["path"] for e in r.json()["errors"]]

    assert errors({"kind": "launch", "config": {}}) == ["kind"]
    assert errors({"kind": "flight"}) == ["config"]
    assert errors({"kind": "flight", "config": {}}) == ["vehicle"]
    for name in ("nope", "../../etc/passwd", "/etc/passwd"):
        assert errors({"kind": "flight", "config": {"vehicle": name}}) == ["vehicle"]
    vehicle["stages"][0]["parts"][0]["count"] = 0
    assert errors({"kind": "train", "config": {"vehicle": vehicle, "algorithm": {"type": "ppo", "clip": -1}}}) == ["vehicle.stages.0.parts.0.count", "algorithm.clip"]
    assert client.get("/api/runs").json() == []


def test_files_named_in_a_configuration_are_found_from_anywhere(client, workspace, store):
    """Relative to the vehicles folder inside a vehicle, to the workspace elsewhere."""
    for path in ("configs/vehicles/cad/body.step", "configs/logs/hop.csv"):
        (workspace.root / path).parent.mkdir(parents=True, exist_ok=True)
        (workspace.root / path).touch()
    vehicle = {"name": "x", "stages": [{"cad": {"file": "cad/body.step"}}]}
    config = {"name": "succeed", "vehicle": vehicle, "log": "configs/logs/hop.csv"}
    run = store.get(client.post("/api/runs", json={"kind": "calibrate", "config": config}).json()["id"])
    assert run.config["vehicle"]["stages"][0]["cad"]["file"] == str(workspace.folder("vehicles") / "cad" / "body.step")
    assert run.config["log"] == str(workspace.folder("logs") / "hop.csv")
    wait_for_end(client, run.id)


def test_results(client, finished):
    url = f"/api/runs/{finished.id}"
    detail = client.get(url).json()
    assert detail["checkpoints"] == ["best.pt"] and detail["snapshots"] == [10]
    assert detail["artifacts"] == ["flights.json", "flow.json", "plots/report.html"]
    assert client.get(url + "/flights").json() == {"flights": [{"apogee": 2.0}, {"apogee": None}], "statistics": {"apogee": {"mean": 2.0}}}
    assert client.get(url + "/flow").json() == [{"mach": 0.8, "alpha": 0.0}]

    r = client.get(url + "/flights/1?channels=altitude,nav_altitude")
    header, arrays = container.decode(r.content)
    assert r.headers["content-type"] == "application/x-ember"
    assert header["summary"] == {"apogee": 3.0} and header["channels"] == ["altitude", "speed"] and set(arrays) == {"time", "altitude"}
    assert set(container.decode(client.get(url + "/flights/0").content)[1]) == {"time", "altitude", "speed"}
    assert container.decode(client.get(url + "/snapshots/10").content)[0] == {"iteration": 10}
    assert container.decode(client.get(url + "/flow/0").content)[0]["mach"] == 0.8
    for missing in ("/flights/7", "/flights/-1", "/snapshots/11", "/flow/1"):
        assert client.get(url + missing).status_code == 404
    (finished.path / "rollouts" / "20.npz").write_bytes((finished.path / "rollouts" / "10.npz").read_bytes()[:300])
    assert client.get(url + "/snapshots/20").status_code == 409  # still being written


def test_the_flights_of_a_batch_on_one_clock(client, store):
    """Flights end at different times, and not every one is saved."""
    run = store.create("flight", "batch", {})
    for n, end in ((0, 2.0), (3, 1.0)):
        t = np.linspace(0.0, end, 11)
        Flight(t, {"altitude": 10.0 * t, "position": np.column_stack([t, 2 * t, 10.0 * t])}, [], {}).save(run.file("artifacts", "flights", f"{n}.npz"))
    run.file("artifacts", "flights.json").write_text('{"flights": [{}, {}, {}, {}], "statistics": {}, "saved": [0, 3]}')
    url = f"/api/runs/{run.id}/ensemble"
    header, arrays = container.decode(client.get(url + "?channels=altitude,position,mach&points=5").content)
    assert header == {"flights": [0, 3]} and set(arrays) == {"time", "altitude", "position"}
    np.testing.assert_allclose(arrays["time"], [0, 0.5, 1, 1.5, 2])
    np.testing.assert_allclose(arrays["altitude"], [[0, 5, 10, 15, 20], [0, 5, 10, np.nan, np.nan]])
    np.testing.assert_allclose(arrays["position"][0, 1], [0.5, 1.0, 5.0])
    header, arrays = container.decode(client.get(url + "?channels=altitude&points=3&end=0.4").content)
    np.testing.assert_allclose(arrays["altitude"], [[0, 2, 4], [0, 2, 4]], rtol=1e-6)
    assert client.get(url + "?channels=altitude&end=-1").status_code == 422


def test_runs_without_results_answer_with_empty_lists(client, store):
    run = store.create("train", "empty", {})
    assert client.get(f"/api/runs/{run.id}/flights").json() == {"flights": [], "statistics": {}, "saved": []}
    header, arrays = container.decode(client.get(f"/api/runs/{run.id}/ensemble?channels=altitude").content)
    assert header == {"flights": []} and list(arrays) == ["time"]
    assert client.get(f"/api/runs/{run.id}/flow").json() == []
    assert client.get(f"/api/runs/{run.id}/metrics").json() == {"rows": [], "next": 0}


def test_artifacts_stay_inside_their_folder(client, finished):
    url = f"/api/runs/{finished.id}/artifacts/"
    r = client.get(url + "plots/report.html")
    assert r.status_code == 200 and r.headers["content-security-policy"] == "sandbox"  # its script does not run
    finished.file("artifacts", "report.pdf").write_bytes(b"%PDF")
    assert "content-security-policy" not in client.get(url + "report.pdf").headers  # browsers show no PDF in a sandbox
    os.symlink("/etc/hosts", finished.path / "artifacts" / "link.txt")
    for path in ("%2e%2e/run.json", "plots/%2e%2e/%2e%2e/run.json", "%2fetc%2fhosts", "/etc/hosts", "link.txt", "plots", "", "nope.txt", "a%00b"):
        assert client.get(url + path).status_code == 404, path


@pytest.mark.parametrize("run_id", ["%2e%2e", "%2e%2e%2fconfigs", "nope", ".trash", "%00"])
def test_run_ids_stay_inside_the_folder(client, workspace, run_id):
    (workspace.root / "runs").mkdir(parents=True)
    (workspace.root / "run.json").write_text(json.dumps({"id": "x", "status": "done", "kind": "flight"}))
    for request in (client.get, client.delete):
        assert request(f"/api/runs/{run_id}").status_code in (404, 405)
    assert (workspace.root / "run.json").exists()


def test_newest_runs_come_first(client, store):
    for stamp in ("20260101-120000", "20261231-120000", "20260601-120000"):
        run = store.create("train", "x", {})
        run.path.rename(store.root / f"{stamp}-x-0000")
        store.get(f"{stamp}-x-0000").update(id=f"{stamp}-x-0000")
    assert [r["id"][:8] for r in client.get("/api/runs").json()] == ["20261231", "20260601", "20260101"]


def test_runs_started_from_a_terminal_are_listed(client, store):
    run = jobs.create_job(store, "flight", {"name": "elsewhere", "vehicle": "v.yaml"})
    for name, text in (("notes", None), ("damaged", "{"), ("something-else", "{}"), ("a-list", "[]")):
        (store.root / name).mkdir()
        if text:
            (store.root / name / "run.json").write_text(text)
    assert [r["id"] for r in client.get("/api/runs").json()] == [run.id]
    run.update(name="renamed")
    assert client.get("/api/runs").json()[0]["name"] == "renamed"


def test_runs_whose_process_died_are_marked_when_the_server_starts(workspace):
    run = RunStore(workspace.root / "runs").create("train", "overnight", {})
    run.start()
    run.update(pid=2**22 + 1, host=platform.node())  # above the largest process id
    with TestClient(create_app(workspace), base_url=ADDRESS) as client:
        assert "is gone" in wait_for_end(client, run.id)["error"]


def test_configuration_file_is_readable_yaml(client, finished):
    assert yaml.safe_load((finished.path / "config.yaml").read_text()) == client.get(f"/api/runs/{finished.id}").json()["config"]
