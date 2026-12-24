import copy
import json

import numpy as np
import pytest
from studio_support import HOSTILE

from ember_sim.aero import AeroDatabase
from ember_sim.aero.solution import FlowSolution
from ember_sim.geometry import build_geometry
from ember_sim.spec import AeroRunSpec, VehicleSpec


@pytest.fixture
def geometry(vehicle):
    return build_geometry(VehicleSpec.model_validate(vehicle).stages).geometry


@pytest.fixture
def aero_run(app, vehicle, geometry):
    """A run with three solutions, the last of which did not converge, and no database yet."""
    config = AeroRunSpec(name="sweep", vehicle=VehicleSpec.model_validate(vehicle), solver="panel", machs=[0.3], alphas_deg=[0, 4, 8])
    run = app.state.runs.create("aero", "sweep", config)
    for n, alpha in enumerate(np.radians([0, 4, 8])):
        cn = 10.0 * alpha
        FlowSolution("panel", 0.3, float(alpha), ca=np.nan, cn=cn, cm=cn * 0.1 / geometry.ref_diameter, info={"converged": n < 2, "warnings": ["coarse"]}).save(
            run.file("artifacts", "flow", f"{n}.npz"))
    return run


def finish(run, geometry):
    db = AeroDatabase.for_geometry(geometry, "panel method")
    db.points = [FlowSolution.load(run.path / "artifacts" / "flow" / f"{n}.npz").point() for n in range(2)]
    db.save(run.file("artifacts", "database.json"))


def test_results_of_a_run_appear_while_it_works(client, app, aero_run, geometry, vehicle):
    app.state.runs.create("flight", "hop", {})
    (aero_run.path / "artifacts" / "flow" / "3.npz").write_bytes((aero_run.path / "artifacts" / "flow" / "0.npz").read_bytes()[:200])  # being written
    (entry,) = client.get("/api/aero/runs").json()
    assert entry["id"] == aero_run.id and entry["vehicle"] == "Test Rocket" and entry["solver"] == "panel" and entry["alphas_deg"] == [0, 4, 8]
    assert [s["n"] for s in entry["solutions"]] == [0, 1, 2] and not entry["database"]
    straight, tilted, failed = entry["solutions"]
    assert straight["ca"] is None and straight["cp"] is None and straight["cn_alpha"] is None  # 0 / 0
    assert tilted["cn_alpha"] == pytest.approx(10.0) and tilted["cp"] == pytest.approx(0.1)
    assert failed["converged"] is False and failed["warnings"] == ["coarse"]
    assert entry["failures"] == []
    lost = {"mach": 0.3, "alpha": 0.2, "phi": 0.0, "error": "diverged"}
    (aero_run.path / "artifacts" / "flow.json").write_text(json.dumps([{"n": 0, "mach": 0.3}, lost]))
    assert client.get("/api/aero/runs").json()[0]["failures"] == [lost]
    assert [s["n"] for s in entry["samples"]] == [0, 1]  # what did not converge is not a result
    shape = client.post("/api/vehicles/analyze", json={"spec": vehicle}).json()["geometry"]
    assert entry["geometry"] == shape and entry["ref_diameter"] == pytest.approx(0.05)

    finish(aero_run, geometry)
    (entry,) = client.get("/api/aero/runs").json()
    assert entry["database"] and entry["geometry"] == shape and len(entry["samples"]) == 2 and entry["samples"][1]["cp"] == pytest.approx(0.1)


def test_a_run_that_cannot_be_read_does_not_hide_the_others(client, app, aero_run):
    broken = app.state.runs.create("aero", "broken", {"vehicle": {"name": "x", "stages": []}})
    unknown = app.state.runs.create("aero", "from a file", {"vehicle": "atlas.yaml"})
    entries = {e["id"]: e for e in client.get("/api/aero/runs").json()}
    assert "stages" in entries[broken.id]["error"] and "error" not in entries[aero_run.id]
    assert entries[unknown.id]["vehicle"] == "atlas.yaml" and entries[unknown.id]["geometry"] is None


def test_life_of_a_database(client, app, workspace, aero_run, geometry, vehicle):
    assert client.get("/api/aero/databases").json() == []
    assert client.post("/api/aero/databases", json={"run": aero_run.id}).status_code == 404  # not finished
    assert client.post("/api/aero/databases", json={"run": "nope"}).status_code == 404
    finish(aero_run, geometry)
    r = client.post("/api/aero/databases", json={"run": aero_run.id})
    assert r.status_code == 201 and r.json()["id"] == aero_run.id
    assert client.post("/api/aero/databases", json={"run": aero_run.id}).json()["file"] == r.json()["file"]
    (entry,) = client.get("/api/aero/databases").json()
    assert entry["description"] == "panel method" and entry["samples"][1]["cp"] == pytest.approx(0.1)
    assert entry["samples"][1]["viscous"] is False

    # The file name works from the folder of the vehicles, for the analysis and for the coefficients.
    plain = client.post("/api/vehicles/analyze", json={"spec": vehicle}).json()
    assert plain["aero_database"] is None
    used = {**vehicle, "aero": {"database": entry["file"]}}
    analysis = client.post("/api/vehicles/analyze", json={"spec": used}).json()
    assert analysis["aero_database"] == {"file": entry["file"], "problem": None} and analysis["cp"] != pytest.approx(plain["cp"], rel=1e-3)
    assert analysis["geometry"] == entry["geometry"]

    longer = copy.deepcopy(used)
    longer["stages"][0]["body"][1]["length"] = 0.7
    analysis = client.post("/api/vehicles/analyze", json={"spec": longer}).json()
    assert "different external shape" in analysis["aero_database"]["problem"] and analysis["geometry"] != entry["geometry"]

    (workspace.folder("aero") / f"{entry['id']}.json").unlink()
    assert "no such file" in client.post("/api/vehicles/analyze", json={"spec": used}).json()["aero_database"]["problem"]


def test_a_damaged_database_is_listed_with_the_reason(client, workspace):
    folder = workspace.folder("aero")
    folder.mkdir(parents=True)
    (folder / "broken.json").write_text("{")
    (folder / "strange.json").write_text('{"points": [], "wingspan": 3}')
    AeroDatabase(0.01, 0.1).save(folder / "tunnel.json")
    broken, strange, tunnel = client.get("/api/aero/databases").json()
    assert "error" in broken and "wingspan" in strange["error"]
    assert tunnel["samples"] == [] and tunnel["geometry"] == "" and tunnel["file"] == "../aero/tunnel.json"


@pytest.mark.parametrize("name", HOSTILE)
def test_only_runs_become_databases(client, workspace, name):
    assert client.post("/api/aero/databases", json={"run": name}).status_code == 404
    assert not workspace.folder("aero").exists()


def test_coefficients_come_with_the_air_they_are_for(client, vehicle):
    body = {"spec": vehicle, "machs": [0.3], "alphas_deg": [0], "altitude": 1000}
    air = client.post("/api/vehicles/aero", json=body).json()["air"]
    assert air["density"] == pytest.approx(1.1117, rel=1e-3) and air["sound_speed"] == pytest.approx(336.4, rel=1e-3)
