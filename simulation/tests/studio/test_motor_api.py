import base64
import json

import numpy as np
import pytest

from ember_sim.propulsion import thrustcurve

ENG = b"""; made up for this test
Z9 29 114 0 0.050 0.100 Acme
0.05 20.0
1.00 20.0
1.05 0.0
"""

GRAIN = {
    "kind": "grain", "name": "K-test", "grains": [{"outer_diameter": 0.046, "length": 0.1, "core_diameter": 0.02, "count": 3}],
    "nozzle": {"throat_diameter": 0.012, "exit_diameter": 0.028}, "case_mass": 0.6, "case_diameter": 0.054, "case_length": 0.33,
}


def test_library(client):
    motors = client.get("/api/motors").json()
    f15 = next(m for m in motors if m["id"] == "Estes F15")
    assert f15["name"] == "F15" and f15["manufacturer"] == "Estes" and f15["class"] == "F"
    assert f15["diameter"] == pytest.approx(0.029) and f15["impulse"] == pytest.approx(48.8, rel=0.01) and f15["propellant_mass"] == pytest.approx(0.060)
    assert [m["id"] for m in client.get("/api/motors?q=estes f15&diameter=0.029").json()] == ["Estes F15"]
    assert client.get("/api/motors?q=estes f15&diameter=0.054").json() == []

    curve = client.get("/api/motors/Estes F15").json()
    assert curve["id"] == "Estes F15" and np.trapezoid(curve["thrust"], curve["time"]) == pytest.approx(curve["impulse"])
    assert curve["mass"][0] == pytest.approx(curve["total_mass"]) and curve["mass"][-1] == pytest.approx(curve["total_mass"] - curve["propellant_mass"])
    r = client.get("/api/motors/Estes F16")
    assert r.status_code == 404 and "F15" in r.json()["detail"]  # suggests what there is


def test_imported_motors_can_be_flown_by_name(client, workspace, vehicle):
    vehicle = json.loads(json.dumps(vehicle).replace("Estes F15", "Acme Z9"))
    client.post("/api/vehicles", json={"spec": vehicle})
    assert client.get("/api/vehicles").json()[0]["mass"] is None  # nobody knows this motor yet
    r = client.post("/api/motors/import", files={"file": ("../acme.eng", ENG)})
    assert r.status_code == 201 and [m["id"] for m in r.json()] == ["Acme Z9"]
    assert (workspace.root / "configs" / "motors" / "acme.eng").read_bytes() == ENG
    assert "Acme Z9" in [m["id"] for m in client.get("/api/motors").json()]
    analysis = client.post("/api/vehicles/analyze", json={"spec": vehicle}).json()
    assert analysis["motors"][0]["name"] == "Acme Z9" and analysis["warnings"] == []
    assert client.get("/api/vehicles").json()[0]["mass"] == pytest.approx(analysis["mass"]["total"])

    client.post("/api/motors/import", files={"file": ("acme.eng", ENG.replace(b"20.0", b"30.0"))})  # a corrected file replaces the old one
    assert client.get("/api/motors/Acme Z9").json()["impulse"] == pytest.approx(30.0, rel=0.01)
    assert len(list((workspace.root / ".trash").iterdir())) == 1

    for name, data in (("bad.eng", b"nonsense"), ("motor.pdf", ENG)):
        assert client.post("/api/motors/import", files={"file": (name, data)}).status_code == 422
    assert [p.name for p in workspace.folder("motors").iterdir()] == ["acme.eng"]


def test_grain_motor(client):
    m = client.post("/api/motors/simulate", json=GRAIN).json()
    n = len(m["time"])
    assert n > 50 and all(len(m[k]) == n for k in ("thrust", "mass", "pressure", "kn"))
    assert max(m["pressure"]) > 1e6 and m["propellant_mass"] == pytest.approx(3 * 1750 * np.pi / 4 * (0.046**2 - 0.02**2) * 0.1)
    r = client.post("/api/motors/simulate", json={**GRAIN, "nozzle": {"throat_diameter": 0.012}})
    assert r.json()["errors"] == [{"path": "nozzle.exit_diameter", "message": "Field required"}]
    r = client.post("/api/motors/simulate", json={**GRAIN, "case_length": 0.2})
    assert r.status_code == 422 and "the grains are 0.3 m long" in r.json()["detail"]


@pytest.fixture
def catalogue(monkeypatch):
    """Answers like ThrustCurve.org and records the requests."""
    result = {"motorId": "5f4294d2", "manufacturer": "Acme", "designation": "Z9", "commonName": "F20", "impulseClass": "F", "diameter": 29.0, "length": 114.0,
              "totImpulseNs": 20.0, "avgThrustN": 20.0, "burnTimeS": 1.0, "propWeightG": 50.0, "totalWeightG": 100.0, "dataFiles": 1}
    requests = []

    def post(url, body):
        requests.append(json.loads(body))
        if url.endswith("search.json"):
            return json.dumps({"results": [result, {**result, "motorId": "without-curve", "dataFiles": 0}]}).encode()
        return json.dumps({"results": [{"motorId": "5f4294d2", "format": "RASP", "source": "cert", "data": base64.b64encode(ENG).decode()}]}).encode()

    monkeypatch.setattr(thrustcurve.ThrustCurveClient.__init__, "__defaults__", (None, post))
    return requests


def test_online_catalogue(client, workspace, catalogue):
    found = client.get("/api/motors/online?q=Acme F20").json()
    assert catalogue[0]["commonName"] == "F20" and catalogue[0]["manufacturer"] == "Acme"
    assert [m["id"] for m in found] == ["5f4294d2"]  # without a thrust curve there is nothing to download
    assert client.post("/api/motors/online/unknown").status_code == 404
    r = client.post("/api/motors/online/5f4294d2")
    assert r.status_code == 201 and r.json()["id"] == "Acme Z9"
    assert len(list(workspace.folder("motors").iterdir())) == 1
    assert client.get("/api/motors/Acme Z9").status_code == 200
    client.get("/api/motors/online?q=M")
    assert catalogue[-1]["impulseClass"] == "M" and "manufacturer" not in catalogue[-1]
    assert client.get("/api/motors/online?q=").status_code == 422


def test_unreachable_catalogue(client, monkeypatch):
    def offline(url, body):
        raise OSError("no route to host")

    monkeypatch.setattr(thrustcurve.ThrustCurveClient.__init__, "__defaults__", (None, offline))
    r = client.get("/api/motors/online?q=F15")
    assert r.status_code == 502 and "cannot reach ThrustCurve.org" in r.json()["detail"]
