"""Uploading flight logs and reading them back."""

import json
import math
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest
from studio_support import HOSTILE

from ember_sim.spec import CalibrationSpec
from ember_sim.studio.example_log import ExampleLog
from ember_sim.studio.routes import logs
from ember_sim.sysid.ember_records import SD_RECORD

G0 = 9.80665


def flight(feet=False):
    """Two seconds of thrust and a coast, as an altimeter would export it."""
    t = np.arange(-1.0, 9.0, 0.05)
    boost, coast = np.clip(t, 0.0, 2.0), np.maximum(t - 2.0, 0.0)
    height = np.maximum(0.5 * 50.0 * boost**2 + 100.0 * coast - 0.5 * G0 * coast**2, 0.0)
    unit, factor = ("ft", 0.3048) if feet else ("m", 1.0)
    return f"Altimeter 7\nTime (s),Altitude ({unit}),Beeps\n" + "".join(f"{a + 20:.2f},{h / factor:.2f},yes\n" for a, h in zip(t, height))


def upload(client, name="flight 3.csv", content=None):
    return client.post("/api/logs", files={"file": (name, content if content is not None else flight(feet=True))})


def test_upload(client, workspace):
    r = upload(client)
    assert r.status_code == 201, r.text
    log = r.json()
    assert log["id"] == "flight 3.csv" and log["path"] == "configs/logs/flight 3.csv" and (workspace.root / log["path"]).read_text() == flight(feet=True)
    assert log["columns"] == ["Time (s)", "Altitude (ft)", "Beeps"] and log["preview"][0] == ["19.00", "0.00", "yes"]
    assert log["guesses"] == {"time": "Time (s)", "altitude": "Altitude (ft)"} and log["scales"] == {"altitude": 0.3048} and log["problem"] is None
    assert log["liftoff"]["time"] == pytest.approx(20.0, abs=0.2) and log["apogee"] == pytest.approx(28.95, abs=0.06), "the record ends while the rocket still climbs"
    signal = log["signals"]["altitude"]
    assert signal["unit"] == "m" and max(signal["value"]) == pytest.approx(100.0 + 100.0 * 7.0 - 0.5 * G0 * 49.0, abs=2.0) and len(signal["time"]) == len(signal["value"])
    assert log["quantities"]["specific_force.z"]["label"] and log["quantities"]["gimbal_command.x"]["unit"] == "rad"
    second = upload(client).json()
    assert second["id"] == "flight 3-2.csv", "an upload never replaces another one"
    assert [entry["id"] for entry in client.get("/api/logs").json()] == ["flight 3-2.csv", "flight 3.csv"]


def test_what_is_uploaded_can_be_calibrated_with(client):
    log = upload(client).json()
    vehicle = {"name": "r", "stages": [{"body": [{"type": "nose_cone", "length": 0.2, "diameter": 0.05}, {"type": "body_tube", "length": 0.5, "diameter": 0.05}]}]}
    config = {"vehicle": vehicle, "log": log["path"], "columns": log["guesses"], "scales": log["scales"]}
    run = client.post("/api/runs", json={"kind": "calibrate", "config": config})
    assert run.status_code == 201, run.text
    stored = client.get(f"/api/runs/{run.json()['id']}").json()["config"]
    log = Path(CalibrationSpec.model_validate(stored).log)
    assert log.is_absolute() and log.parts[-3:] == ("configs", "logs", "flight 3.csv")


def test_columns_chosen_by_hand(client):
    upload(client, "a.csv", "a,b,c\n" + "\n".join(f"{0.1 * k:.1f},{5 * max(k - 20, 0) ** 2 / 100:.3f},{k}" for k in range(80)))
    log = client.post("/api/logs/a.csv", json={}).json()
    assert log["guesses"] == {} and log["signals"] == {} and log["problem"]["key"] == "columns" and "which column of a.csv is the time" in log["problem"]["text"]
    assert [note["key"] for note in log["notes"]] == ["titles"]
    log = client.post("/api/logs/a.csv", json={"columns": {"time": "a", "altitude": "b"}, "time_offset": 2.0}).json()
    assert log["problem"] is None and log["liftoff"] == {"time": 2.0, "uncertainty": 0.0, "method": "as given"} and max(log["signals"]["altitude"]["value"]) == pytest.approx(174.05)
    assert log["notes"] == [], "what was guessed no longer matters"
    assert "no column 'z'" in client.post("/api/logs/a.csv", json={"columns": {"time": "a", "altitude": "z"}}).json()["problem"]["text"]


def test_a_log_without_a_launch_shows_its_signals(client):
    """So that people can see where it is, and say so."""
    t = np.arange(100.0, 160.0, 0.05)
    log = upload(client, "bench.csv", "Time (s),Altitude,Accel (g)\n" + "".join(f"{a:.2f},{200 + 0.1 * (k % 2)},{1 + 0.3 * (a > 130)}\n" for k, a in enumerate(t))).json()
    assert log["problem"]["key"] == "launch" and "neither a climb nor a push" in log["problem"]["text"] and log["liftoff"] is None and log["apogee"] is None
    altitude, force = (log["signals"][name] for name in ("altitude", "specific_force.z"))
    assert altitude["time"][0] == 100.0 and altitude["time"][-1] == pytest.approx(159.95) and len(altitude["time"]) == 600
    assert altitude["value"][0] == 200.0 and max(force["value"]) == pytest.approx(1.3 * G0), "as the instruments show them"
    assert [note["key"] for note in log["notes"]] == ["unit"], "what the units are matters here, too"
    log = client.post("/api/logs/bench.csv", json={"time_offset": 130.0}).json()
    assert log["problem"] is None and log["liftoff"]["time"] == 130.0 and log["signals"]["altitude"]["value"][0] == pytest.approx(0.0, abs=0.1)


def test_recordings_of_the_rocket(client):
    t = np.arange(0.0, 6.0, 0.005)
    records = np.zeros(len(t), SD_RECORD)
    records["magic"], records["seq"], records["t_us"], records["state"] = 0x4C45, np.arange(len(t)), 1e6 * t, np.where(t < 2.0, 1, 2)
    records["accel"][:, 2] = np.where(t < 2.0, G0, 25.0) / (0.488e-3 * G0)
    records["pressure"] = 101325.0 * (1 - 0.5 * 15.0 * np.maximum(t - 2.0, 0.0) ** 2 / 44330.0) ** 5.255
    log = upload(client, "flight000.bin", records.tobytes()).json()
    assert log["problem"] is None and log["liftoff"]["time"] == pytest.approx(2.0, abs=0.05) and "accelerometer" in log["liftoff"]["method"]
    assert set(log["columns"]) == set(log["signals"]) >= {"altitude", "specific_force.z", "omega.x", "gimbal_command.y"} and log["guesses"] == {} and log["preview"] == []
    assert math.isclose(max(log["signals"]["altitude"]["value"]), 120.0, rel_tol=0.02) and len(log["signals"]["altitude"]["time"]) <= 600


def test_the_climb_gets_most_of_the_points(client):
    """A plot of a flight under a large parachute would otherwise show the climb with a dozen of them."""
    t = np.arange(0.0, 200.0, 0.05)
    height = np.where(t < 12.0, np.maximum(0.5 * 40.0 * np.clip(t - 2.0, 0.0, 2.0) ** 2 + 80.0 * np.maximum(t - 4.0, 0.0) - 0.5 * G0 * np.maximum(t - 4.0, 0.0) ** 2, 0.0), 400.0 - 2.0 * (t - 12.0))
    log = upload(client, "long.csv", "Time (s),Altitude (m)\n" + "".join(f"{a:.2f},{h:.2f}\n" for a, h in zip(t, height))).json()
    time = np.array(log["signals"]["altitude"]["time"])
    assert len(time) <= 600 and (time <= log["apogee"]).sum() == round(20.0 * log["apogee"]) + 1, "nothing of the climb is left out"
    assert time[-1] == pytest.approx(199.95) and (np.diff(time) > 0.0).all()


@pytest.fixture
def example(monkeypatch):
    """Logs without a flight; the one of ``test_example_log.py`` takes a simulator."""
    def made(spec, base_dir=None):
        label = json.dumps({"vehicle": spec.vehicle.name, "parameters": {"thrust_scale": 0.95}})
        return ExampleLog(f"{spec.vehicle.name} simulated.csv", f"# ember.simulated: {label}\n{flight()}".encode())

    monkeypatch.setattr(logs, "example_log", made)


def test_an_example_is_kept_once_and_says_what_it_is(client, vehicle, example):
    log = client.post("/api/logs/example", json={"vehicle": vehicle}).json()
    assert log["id"] == "Test Rocket simulated.csv" and log["simulated"] == {"vehicle": "Test Rocket", "parameters": {"thrust_scale": 0.95}} and log["problem"] is None
    assert client.post("/api/logs/example", json={"vehicle": vehicle}).json()["id"] == log["id"]
    other = client.post("/api/logs/example", json={"vehicle": {**vehicle, "name": "Test"}}).json()
    assert other["id"] == "Test simulated.csv" and upload(client).json()["simulated"] is None
    assert {entry["id"]: entry["simulated"] and entry["simulated"]["vehicle"] for entry in client.get("/api/logs").json()} == {"Test Rocket simulated.csv": "Test Rocket", "Test simulated.csv": "Test", "flight 3.csv": None}


def test_an_example_that_cannot_be_flown(client, vehicle, monkeypatch):
    def made(spec, base_dir=None):
        raise ValueError("Test Rocket does not leave the pad")

    monkeypatch.setattr(logs, "example_log", made)
    r = client.post("/api/logs/example", json={"vehicle": vehicle})
    assert r.status_code == 422 and "does not leave the pad" in r.json()["detail"]
    assert client.post("/api/logs/example", json={"vehicle": {"name": "x", "stages": 3}}).status_code == 422 and client.get("/api/logs").json() == []


def test_a_deleted_log_can_be_found_in_the_trash(client, workspace):
    log = upload(client).json()
    assert client.delete(f"/api/logs/{quote(log['id'])}").json() == {"id": "flight 3.csv"}
    assert client.get("/api/logs").json() == [] and not (workspace.root / log["path"]).exists()
    assert [p.read_text() for p in workspace.root.rglob("*.csv")] == [flight(feet=True)]
    assert client.delete("/api/logs/flight%203.csv").status_code == 404
    (workspace.root / "secrets").write_text("x")
    for name in filter(None, HOSTILE):
        assert client.delete(f"/api/logs/{quote(name, safe='')}").status_code in (404, 405, 422)
    assert (workspace.root / "secrets").exists()


def test_what_is_no_log_is_refused(client):
    for name, content, reason in (("diary.txt", "today we launched a rocket\n", "holds no table"), ("flight000.bin", b"EL and nothing more", "holds no record"), ("a.pdf", "x", "cannot be read here")):
        r = upload(client, name, content)
        assert r.status_code == 422 and reason in r.json()["detail"] and "/tmp" not in r.json()["detail"]
    assert client.get("/api/logs").json() == []
    assert client.post("/api/logs/nothing.csv", json={}).status_code == 404
    for name in filter(None, HOSTILE):
        assert client.post(f"/api/logs/{quote(name, safe='')}", json={}).status_code in (404, 405, 422)
