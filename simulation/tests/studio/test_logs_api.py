"""Uploading flight logs and reading them back."""

import math
from urllib.parse import quote

import numpy as np
import pytest
from studio_support import HOSTILE

from ember_sim.spec import CalibrationSpec
from ember_sim.sysid.ember_records import _SD_RECORD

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
    assert CalibrationSpec.model_validate(stored).log.endswith("configs/logs/flight 3.csv") and stored["log"].startswith("/")


def test_columns_chosen_by_hand(client):
    upload(client, "a.csv", "a,b,c\n" + "\n".join(f"{0.1 * k:.1f},{5 * max(k - 20, 0) ** 2 / 100:.3f},{k}" for k in range(80)))
    log = client.post("/api/logs/a.csv", json={}).json()
    assert log["guesses"] == {} and log["signals"] == {} and "which column of a.csv is the time" in log["problem"]
    log = client.post("/api/logs/a.csv", json={"columns": {"time": "a", "altitude": "b"}, "time_offset": 2.0}).json()
    assert log["problem"] is None and log["liftoff"] == {"time": 2.0, "uncertainty": 0.0, "method": "as given"} and max(log["signals"]["altitude"]["value"]) == pytest.approx(174.05)
    assert "no column 'z'" in client.post("/api/logs/a.csv", json={"columns": {"time": "a", "altitude": "z"}}).json()["problem"]


def test_recordings_of_the_rocket(client):
    t = np.arange(0.0, 6.0, 0.005)
    records = np.zeros(len(t), _SD_RECORD)
    records["magic"], records["seq"], records["t_us"], records["state"] = 0x4C45, np.arange(len(t)), 1e6 * t, np.where(t < 2.0, 1, 2)
    records["accel"][:, 2] = np.where(t < 2.0, G0, 25.0) / (0.488e-3 * G0)
    records["pressure"] = 101325.0 * (1 - 0.5 * 15.0 * np.maximum(t - 2.0, 0.0) ** 2 / 44330.0) ** 5.255
    log = upload(client, "flight000.bin", records.tobytes()).json()
    assert log["problem"] is None and log["liftoff"]["time"] == pytest.approx(2.0, abs=0.05) and "accelerometer" in log["liftoff"]["method"]
    assert set(log["columns"]) == set(log["signals"]) >= {"altitude", "specific_force.z", "omega.x", "gimbal_command.y"} and log["guesses"] == {} and log["preview"] == []
    assert math.isclose(max(log["signals"]["altitude"]["value"]), 120.0, rel_tol=0.02) and len(log["signals"]["altitude"]["time"]) <= 600


def test_what_is_no_log_is_refused(client):
    for name, content, reason in (("diary.txt", "today we launched a rocket\n", "holds no table"), ("flight000.bin", b"EL and nothing more", "holds no record"), ("a.pdf", "x", "cannot be read here")):
        r = upload(client, name, content)
        assert r.status_code == 422 and reason in r.json()["detail"] and "/tmp" not in r.json()["detail"]
    assert client.get("/api/logs").json() == []
    assert client.post("/api/logs/nothing.csv", json={}).status_code == 404
    for name in filter(None, HOSTILE):
        assert client.post(f"/api/logs/{quote(name, safe='')}", json={}).status_code in (404, 405, 422)
