import base64

import pytest
from studio_support import HOSTILE

from ember_sim.deploy import export, firmware, rehearsal
from ember_sim.deploy.cpp import NotExportable
from ember_sim.deploy.export import Export, ExportError
from ember_sim.deploy.firmware import FirmwareStatus
from ember_sim.deploy.rehearsal import Moment, Rehearsal
from ember_sim.runs import json_safe
from ember_sim.sim.result import Flight, FlightEvent


@pytest.fixture
def run(app):
    run = app.state.runs.create("train", "steady hand", {})
    for name in ("best.pt", "0010.pt"):
        run.file("checkpoints", name).write_bytes(b"")
    return run


@pytest.fixture
def exported(monkeypatch):
    """The exporter gives back what it was asked for."""
    asked = []

    def fake(source, target, class_name):
        asked.append((source, target, class_name))
        files = {"policy_controller.h": b"// a header", "policy_controller.cpp": "// \u2014".encode()} if target == "cpp" else {"policy.onnx": b"\x08\x07"}
        return Export(target, files, {"target": target, "parity": None, "largest": float("nan")})

    monkeypatch.setattr(export, "export_policy", fake)
    return asked


def test_a_run_is_exported(client, run, exported):
    answer = client.post("/api/deploy/export", json={"run": run.id}).json()
    assert answer["files"] == [{"name": "policy_controller.h", "text": "// a header"}, {"name": "policy_controller.cpp", "text": "// \u2014"}]
    assert answer["report"] == {"target": "cpp", "parity": None, "largest": None}
    (onnx,) = client.post("/api/deploy/export", json={"run": run.id, "checkpoint": "0010.pt", "target": "onnx", "class_name": "Atlas"}).json()["files"]
    assert base64.b64decode(onnx["base64"]) == b"\x08\x07" and "text" not in onnx
    folder = run.path / "checkpoints"
    assert exported == [(folder / "best.pt", "cpp", "PolicyController"), (folder / "0010.pt", "onnx", "Atlas")]


def test_a_checkpoint_in_the_workspace_is_exported(client, workspace, tmp_path, exported):
    file = workspace.root / "policies" / "old.pt"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"")
    (tmp_path / "outside.pt").write_bytes(b"")
    assert client.post("/api/deploy/export", json={"checkpoint": "policies/old.pt"}).status_code == 200
    assert exported[0][0] == file
    (workspace.root / "link.pt").symlink_to(tmp_path / "outside.pt")
    for name in ("../outside.pt", str(tmp_path / "outside.pt"), "link.pt", "policies", "policies/none.pt", *HOSTILE):
        assert client.post("/api/deploy/export", json={"checkpoint": name}).status_code in (404, 422), name
    assert len(exported) == 1


def test_requests_that_make_no_sense(client, app, run, exported):
    post = lambda **body: client.post("/api/deploy/export", json=body)  # noqa: E731
    assert post().status_code == 422 and "name a run or a checkpoint" in post().json()["detail"]
    assert post(run="nope").status_code == 404
    for name in HOSTILE:
        assert post(run=name).status_code == 404 and post(run=run.id, checkpoint=name).status_code == 404
    empty = app.state.runs.create("train", "just begun", {})
    assert post(run=empty.id).status_code == 404 and "has not saved a checkpoint" in post(run=empty.id).json()["detail"]
    assert post(run=run.id, target="fortran").status_code == 422
    assert post(run=run.id, class_name="x; rm").json()["errors"][0]["path"] == "class_name"
    assert not exported


@pytest.mark.parametrize("error, status", [(NotExportable("sees velocity"), 422), (ExportError("0.3 degrees away"), 500), (FileNotFoundError("no firmware"), 501)])
def test_the_reason_reaches_the_user(client, run, monkeypatch, error, status):
    def fails(*_, **__):
        raise error

    monkeypatch.setattr(export, "export_policy", fails)
    answer = client.post("/api/deploy/export", json={"run": run.id})
    assert answer.status_code == status and str(error) in answer.json()["detail"]


def test_firmware_availability(client, monkeypatch):
    monkeypatch.setattr(firmware, "firmware_status", lambda: FirmwareStatus("/home/me/firmware", None, "there is no C++ compiler"))
    assert client.get("/api/deploy/firmware").json() == {"source": "/home/me/firmware", "compiler": None, "problem": "there is no C++ compiler"}


def test_rehearsal_of_a_flight(client, app, vehicle, run, monkeypatch):
    asked = []

    def fake(mission, number, store):
        asked.append((mission.vehicle.name, number))
        events = [FlightEvent("flight_computer", 3.6, 60.0, 30.0, "APOGEE"), FlightEvent("release", 3.6, 60.0, 30.0), FlightEvent("apogee", 5.0, 90.0, 2.0)]
        flight = Flight(None, {}, events, {"apogee": 90.0, "landing_speed": float("nan")})
        return Rehearsal(flight, [Moment("ARMED", 0.0, 0.4, 0.0)], ["The flight computer did not notice the launch"])

    monkeypatch.setattr(rehearsal, "rehearse", fake)
    flight = app.state.runs.create("flight", "hop", {"vehicle": vehicle, "flights": 3})
    answer = client.post("/api/deploy/rehearsal", json={"run": flight.id, "flight": 2}).json()
    assert asked == [("Test Rocket", 2)] and answer["problems"] == ["The flight computer did not notice the launch"]
    assert answer["moments"] == [{"state": "ARMED", "time": 0.0, "altitude": 0.4, "speed": 0.0}]
    assert [e["name"] for e in answer["events"]] == ["apogee"], "what really happened; the beliefs of the flight computer are its moments"
    assert answer["summary"] == {"apogee": 90.0, "landing_speed": None}

    post = lambda **body: client.post("/api/deploy/rehearsal", json=body)  # noqa: E731
    assert post(run=flight.id, flight=3).json()["errors"][0]["path"] == "flight"
    assert post(run=run.id).status_code == 422 and "not a flight" in post(run=run.id).json()["detail"]
    assert post(run="nope").status_code == 404
    monkeypatch.undo()
    assert "does not run on the flight computer" in post(run=flight.id).json()["detail"]
    assert json_safe(answer) == answer
