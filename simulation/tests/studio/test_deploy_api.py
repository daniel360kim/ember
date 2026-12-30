import base64
from types import SimpleNamespace

import numpy as np
import pytest
from studio_support import HOSTILE

from ember_sim.deploy import export, firmware, rehearsal
from ember_sim.deploy.cpp import NotExportable
from ember_sim.deploy.export import Export, ExportError
from ember_sim.deploy.firmware import Answer, Edit, FirmwareStatus, LaunchCheck
from ember_sim.deploy.rehearsal import Moment, Rehearsal
from ember_sim.sim.result import Flight, FlightEvent
from ember_sim.studio import container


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


@pytest.fixture
def rehearsed(monkeypatch):
    """The rehearsal says what it was asked for, and gives back a made-up flight."""
    asked = []

    def fake(mission, number, store):
        asked.append((mission.vehicle.name, mission.controller, number))
        events = [FlightEvent("flight_computer", 3.6, 60.0, 30.0, "APOGEE"), FlightEvent("apogee", 5.0, 90.0, 2.0)]
        flight = Flight(np.array([0.0, 5.0]), {"altitude": np.array([0.0, 90.0])}, events, {"apogee": 90.0, "landing_speed": float("nan")})
        return Rehearsal(flight, [Moment("ARMED", 0.0, 0.4, 0.0)], ["The flight computer did not notice the launch"])

    monkeypatch.setattr(rehearsal, "rehearse", fake)
    return asked


def test_rehearsal_of_a_flight(client, app, vehicle, run, rehearsed, monkeypatch):
    mission = {"vehicle": vehicle, "flights": 3, "controller": {"type": "firmware", "kp": 0.7}}
    flight = app.state.runs.create("flight", "hop", mission)
    for body in ({"run": flight.id}, {"mission": mission}):
        header, arrays = container.decode(client.post("/api/deploy/rehearsal", json={**body, "flight": 2}).content)
        assert header["problems"] == ["The flight computer did not notice the launch"]
        assert header["moments"] == [{"state": "ARMED", "time": 0.0, "altitude": 0.4, "speed": 0.0}]
        assert [e["name"] for e in header["events"]] == ["flight_computer", "apogee"] and header["summary"] == {"apogee": 90.0, "landing_speed": None}
        assert arrays["altitude"].tolist() == [0.0, 90.0]
    assert [(name, controller.kp, number) for name, controller, number in rehearsed] == [("Test Rocket", 0.7, 2)] * 2

    post = lambda **body: client.post("/api/deploy/rehearsal", json=body)  # noqa: E731
    assert post(run=flight.id, flight=3).json()["errors"][0]["path"] == "flight"
    assert post(run=run.id).status_code == 422 and "not a flight" in post(run=run.id).json()["detail"]
    assert post(run="nope").status_code == 404 and post().status_code == 422
    assert post(mission={**mission, "flights": 0}).json()["errors"][0]["path"] == "flights"
    monkeypatch.undo()
    lqr = post(mission={**mission, "controller": {"type": "lqr"}}).json()
    assert "does not run on the flight computer" in lqr["detail"] and lqr["errors"][0]["path"] == "controller"


def test_a_policy_goes_on_board_by_the_id_of_its_run(client, vehicle, run, rehearsed):
    """The library that looks it up knows nothing of the folder of runs of this server."""
    post = lambda controller: client.post("/api/deploy/rehearsal", json={"mission": {"vehicle": vehicle, "controller": controller}})  # noqa: E731
    best = str(run.path / "checkpoints" / "best.pt")
    assert post({"type": "firmware", "policy": run.id}).status_code == post({"type": "policy", "checkpoint": run.id}).status_code == 200
    assert (rehearsed[0][1].policy, rehearsed[1][1].checkpoint) == (best, best)
    nobody = post({"type": "firmware", "policy": "nobody"})
    assert nobody.status_code == 422 and "neither a checkpoint file nor a run" in nobody.json()["detail"]


def test_what_the_flight_computer_does_on_the_nominal_climb(client, vehicle, monkeypatch):
    monkeypatch.setattr(firmware, "check_launch", lambda vehicle, library: LaunchCheck(None, 1.04))
    monkeypatch.setattr(firmware, "check_steering", lambda vehicle, computer: [Answer("+x", 3.0, -2.4, 0.0, -4.0)])
    monkeypatch.setattr(firmware, "linkage", lambda gimbal, folder: Edit(52, "as it is", "as it should be"))
    monkeypatch.setattr(firmware, "mount_problem", lambda gimbal, folder: "not this mount")
    monkeypatch.setattr(firmware.FirmwareController, "from_spec", classmethod(lambda cls, spec, vehicle, dt: SimpleNamespace(library=None)))
    answer = client.post("/api/deploy/check", json={"vehicle": vehicle}).json()
    assert answer["linkage"] == {"file": "servos.h", "line": 52, "old": "as it is", "new": "as it should be"}
    assert answer["mount"] == "not this mount"
    assert answer["answers"] == [{"toward": "+x", "lean_deg": 3.0, "x_deg": -2.4, "y_deg": 0.0, "turn": -4.0}]
    assert answer["launch"]["weakest_thrust"] == 1.04 and answer["launch"]["time"] is None and "does not notice the launch" in answer["launch"]["problem"]
    monkeypatch.undo()
    refused = client.post("/api/deploy/check", json={"vehicle": vehicle})
    assert refused.status_code == 422 and "gimbal" in refused.json()["detail"], "nothing steers the test rocket"
    assert client.post("/api/deploy/check", json={"vehicle": vehicle, "controller": {"type": "pid"}}).status_code == 422


def test_a_firmware_for_crossed_axes_is_not_for_a_polar_mount(tmp_path):
    from ember_sim.spec.vehicle import Gimbal, PolarMount

    header = tmp_path / firmware.LINKAGE.with_name("gimbal_math.h")
    header.parent.mkdir(parents=True)
    header.write_text("struct AxisCal {};", encoding="utf-8")
    crossed, polar = Gimbal(pivot=0.07), Gimbal(pivot=0.07, mount=PolarMount(), zero_deg=(0.5, 0.0))
    assert firmware.mount_problem(crossed, tmp_path) is None and "one servo for x and one for y" in firmware.mount_problem(polar, tmp_path)
    assert firmware.linkage(polar, tmp_path) is None, "its lines are about x and y"
    header.write_text("enum class MountKind { kCross, kPolar };", encoding="utf-8")
    assert firmware.mount_problem(polar, tmp_path) is None
