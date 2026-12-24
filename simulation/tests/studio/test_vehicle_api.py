import copy
import json
import re
from urllib.parse import quote, unquote

import numpy as np
import pytest
import yaml
from studio_support import HOSTILE

from ember_sim.aero import AeroDatabase, AeroPoint
from ember_sim.geometry import build_geometry, combine_mass
from ember_sim.spec import VehicleSpec
from ember_sim.studio import container


def test_life_of_a_vehicle(client, workspace, vehicle):
    assert client.get("/api/vehicles").json() == []
    r = client.post("/api/vehicles", json={"spec": vehicle})
    assert r.status_code == 201 and r.json()["id"] == "test-rocket"
    assert client.post("/api/vehicles", json={"spec": vehicle}).json()["id"] == "test-rocket-2"
    assert client.post("/api/vehicles", json={"spec": vehicle, "id": "Atlas (copy)"}).json()["id"] == "Atlas (copy)"

    spec = r.json()["spec"]
    assert spec["stages"][0]["body"][0]["name"] == "nose_cone"  # what the server filled in comes back
    spec["description"] = "longer"
    spec["stages"][0]["body"][1]["length"] = 0.8
    assert client.put("/api/vehicles/test-rocket", json={"spec": spec}).json() == {"id": "test-rocket", "spec": spec}
    assert client.get("/api/vehicles/test-rocket").json() == {"id": "test-rocket", "spec": spec}
    assert yaml.safe_load((workspace.folder("vehicles") / "test-rocket.yaml").read_text())["schema"] == "ember.vehicle/2"

    row = next(v for v in client.get("/api/vehicles").json() if v["id"] == "test-rocket")
    assert row["description"] == "longer"
    assert row["diameter"] == pytest.approx(0.05) and row["length"] == pytest.approx(1.0) and 0.2 < row["mass"] < 0.5

    assert client.delete("/api/vehicles/test-rocket").status_code == 200
    assert client.get("/api/vehicles/test-rocket").status_code == 404
    assert len(list((workspace.root / ".trash").iterdir())) == 1


def test_a_vehicle_with_mistakes_is_not_saved(client, workspace, vehicle):
    bad = copy.deepcopy(vehicle)
    bad["stages"][0]["body"][1]["length"] = -1
    for r in (client.post("/api/vehicles", json={"spec": bad}), client.put("/api/vehicles/atlas", json={"spec": bad})):
        assert r.status_code == 422
        assert r.json()["errors"] == [{"path": "stages.0.body.1.length", "message": "Input should be greater than 0"}]
    assert workspace.files("vehicles") == {}
    r = client.post("/api/vehicles", json={"vehicle": vehicle})
    assert r.status_code == 422 and r.json()["errors"] == [{"path": "spec", "message": "Field required"}]
    r = client.post("/api/vehicles", content=b"{", headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json()["detail"] == "JSON decode error"


def test_a_file_with_mistakes_is_listed_with_the_reason(client, workspace, vehicle):
    client.post("/api/vehicles", json={"spec": vehicle})
    (workspace.folder("vehicles") / "broken.yaml").write_text("name: x\nstages: []\n")
    broken, fine = client.get("/api/vehicles").json()
    assert broken["id"] == "broken" and broken["error"].startswith("stages:") and broken["length"] is None
    assert "error" not in fine
    assert client.get("/api/vehicles/broken").status_code == 422


@pytest.mark.parametrize("name", [h for h in HOSTILE if h])
def test_ids_cannot_reach_other_files(client, workspace, vehicle, name):
    workspace.folder("vehicles").mkdir(parents=True)
    secret = workspace.root / "configs" / "secrets.yaml"
    secret.write_text("password: 1234")
    url = "/api/vehicles/" + quote(name, safe="").replace(".", "%2e")
    assert client.get(url).status_code == 404
    assert client.delete(url).status_code in (404, 405)
    assert client.put(url, json={"spec": vehicle}).status_code in (404, 405, 422)
    assert client.post("/api/vehicles", json={"spec": vehicle, "id": name}).status_code == 422
    assert secret.read_text() == "password: 1234" and workspace.files("vehicles") == {}


# --- a vehicle being edited ---------------------------------------------------------------


@pytest.fixture
def analyze(client):
    def post(spec):
        r = client.post("/api/vehicles/analyze", json={"spec": spec})
        assert r.status_code == 200, r.text
        return r.json()

    return post


def test_analysis(analyze, vehicle):
    a = analyze(vehicle)
    built = build_geometry(VehicleSpec.model_validate(vehicle).stages)
    assert a["length"] == pytest.approx(0.8) and a["diameter"] == pytest.approx(0.05) and a["ref_area"] == pytest.approx(np.pi * 0.05**2 / 4)
    # An F15 weighs 103 g, 60 g of it propellant.
    assert a["mass"]["propellant"] == pytest.approx(0.060) and a["mass"]["total"] == pytest.approx(built.airframe.mass + 0.103)
    assert a["mass"]["dry"] == pytest.approx(a["mass"]["total"] - 0.060)
    assert sum(i["mass"] for i in a["items"]) == pytest.approx(a["mass"]["total"])
    assert combine_mass(built.items).mass == pytest.approx(built.airframe.mass)
    # The motor sits at the tail, so the CG moves forward as it burns, away from the CP near the fins.
    assert a["cp"] < a["cg"]["loaded"] < a["cg"]["empty"]
    for state in ("loaded", "empty"):
        assert a["stability"][state] == pytest.approx((a["cg"][state] - a["cp"]) / a["diameter"])
    assert a["stability"]["doubt"] == 0.15, "calibres, of fins on a tube"
    ixx, iyy, izz = a["inertia"]["loaded"]
    assert ixx == pytest.approx(iyy, rel=1e-6) and izz < 0.1 * ixx
    motor = a["motors"][0]
    assert motor["mount"] == "main" and motor["name"] == "Estes F15" and motor["class"] == "F" and motor["count"] == 1
    assert a["thrust_to_weight"] == pytest.approx(motor["average_thrust"] / (a["mass"]["total"] * 9.80665))
    assert a["stations"]["nose_cone"] == pytest.approx([0.6, 0.8]) and a["stations"]["main"] == pytest.approx([0.0, 0.114])
    assert a["warnings"] == []


def test_analysis_goes_on_without_a_motor(analyze, client, vehicle):
    v = vehicle
    v["stages"][0]["motors"][0]["motor"] = "Acme Z9"
    a = analyze(v)
    assert a["motors"] == [] and a["thrust_to_weight"] is None and a["mass"]["propellant"] == 0
    assert a["cg"]["loaded"] == a["cg"]["empty"] and "Acme Z9" in a["warnings"][0]
    client.post("/api/vehicles", json={"spec": v})
    assert client.get("/api/vehicles").json()[0]["mass"] is None  # not the mass without its motor
    v["stages"][0]["motors"] = []
    assert analyze(v)["warnings"] == []


def test_nobody_doubts_a_centre_of_pressure_that_was_given(analyze, vehicle):
    vehicle["aero"] = {**vehicle.get("aero", {}), "cp_override": 0.1}
    assert analyze(vehicle)["stability"]["doubt"] is None


def test_weighed_components_can_be_compared_with_the_computed_mass(analyze, vehicle):
    computed = {i["name"]: i["mass"] for i in analyze(vehicle)["items"]}
    vehicle["stages"][0]["body"][1]["mass_override"] = 0.123
    items = {i["name"]: i for i in analyze(vehicle)["items"]}
    assert items["body_tube"]["mass"] == 0.123 and items["body_tube"]["computed"] == pytest.approx(computed["body_tube"])
    assert items["nose_cone"]["computed"] is None and items["main"]["computed"] is None


def test_a_vehicle_that_cannot_be_built_is_explained(client, vehicle):
    v = vehicle
    v["stages"][0]["measured"] = {"mass": 1.0, "cg": [0, 0, 0.4], "inertia": [0.01, 0.01, 0.001], "products": [0.1, 0, 0]}
    r = client.post("/api/vehicles/analyze", json={"spec": v})
    assert r.status_code == 422 and "not positive definite" in r.json()["detail"]


def test_mesh(client, vehicle):
    v = vehicle
    v["stages"][0]["body"][0]["color"] = "#123456"
    r = client.post("/api/vehicles/mesh", json={"spec": v})
    header, arrays = container.decode(r.content)
    parts = {c["name"]: (c, arrays[f"v{i}"], arrays[f"f{i}"]) for i, c in enumerate(header["components"])}
    assert set(parts) == {"nose_cone", "body_tube", "fin_set", "main"}
    assert parts["nose_cone"][0] == {"name": "nose_cone", "type": "nose_cone", "internal": False, "color": "#123456", "opacity": 1.0}
    assert parts["main"][0]["type"] == "motor" and parts["main"][0]["internal"] and not parts["fin_set"][0]["internal"]
    nose, faces = parts["nose_cone"][1:]
    assert nose[:, 2].min() == pytest.approx(0.6) and nose[:, 2].max() == pytest.approx(0.8) and faces.max() < len(nose)


def test_coefficients(client, vehicle):
    body = {"spec": vehicle, "machs": [0.1, 0.5, 1.5], "alphas_deg": [0, 4, 120], "altitude": 0}
    r = client.post("/api/vehicles/aero", json=body).json()
    s = {k: np.array(v, float) for k, v in r["series"].items()}
    assert r["mach"] == body["machs"] and r["alpha_deg"] == body["alphas_deg"]
    assert set(s) == {"ca", "cn", "cm", "cp", "cn_alpha", "ca_friction", "ca_pressure", "ca_base"} and all(v.shape == (3, 3) for v in s.values())
    parts = s["ca_friction"] + s["ca_pressure"] + s["ca_base"]
    np.testing.assert_allclose(parts[:, :2], s["ca"][:, :2], rtol=1e-6)  # the fins are not canted, so nothing else acts along the axis
    assert np.isnan(parts[:, 2]).all() and s["ca"][0, 2] < 0  # flying backwards, the split does not apply
    np.testing.assert_allclose(s["cp"][:, 1], 0.05 * s["cm"][:, 1] / s["cn"][:, 1], rtol=1e-6)

    powered = client.post("/api/vehicles/aero", json={**body, "power_on": True}).json()["series"]
    assert powered["ca_base"][0][0] < r["series"]["ca_base"][0][0]
    assert client.post("/api/vehicles/aero", json={**body, "machs": []}).json()["errors"][0]["path"] == "machs"


def test_coefficients_with_a_database(client, app, workspace, vehicle):
    geometry = build_geometry(VehicleSpec.model_validate(vehicle).stages).geometry
    database = AeroDatabase.for_geometry(geometry)
    database.points = [AeroPoint(m, a, ca=0.9, cn=0.0, cm=0.0) for m in (0.1, 0.5) for a in (0.0, 0.07)]
    workspace.folder("aero").mkdir(parents=True)
    database.save(workspace.folder("aero") / "tunnel.json")
    body = {"spec": vehicle, "machs": [0.5], "alphas_deg": [0]}        # one of the samples, which come back as they are
    assert client.post("/api/vehicles/aero", json={**body, "database": "tunnel"}).json()["series"]["ca"][0][0] == pytest.approx(0.9, rel=1e-3)
    assert client.post("/api/vehicles/aero", json=body).json()["series"]["ca"][0][0] < 0.8
    assert client.post("/api/vehicles/aero", json={**body, "database": "../vehicles/x"}).status_code == 404

    run = app.state.runs.create("aero", "cfd", {})
    r = client.post("/api/vehicles/aero", json={**body, "database": run.id})
    assert r.status_code == 404 and "no aerodynamic database" in r.json()["detail"]
    database.save(run.file("artifacts", "database.json"))
    assert client.post("/api/vehicles/aero", json={**body, "database": run.id}).json()["series"]["ca"][0][0] == pytest.approx(0.9, rel=1e-3)

    client.put("/api/vehicles/mine", json={"spec": vehicle})
    other = copy.deepcopy(vehicle)
    other["stages"][0]["body"][1]["length"] = 0.7
    assert client.post("/api/vehicles/aero", json={**body, "spec": other, "database": "tunnel"}).status_code == 422
    other["aero"] = {"database": "../aero/tunnel.json"}  # while the shape is edited, a stale database is a warning
    r = client.post("/api/vehicles/aero", json={**body, "spec": other})
    assert r.status_code == 200 and "different external shape" in r.json()["warnings"][0]


# --- other formats ----------------------------------------------------------------------------


def upload(client, name, data, url="/api/vehicles/import"):
    return client.post(url, files={"file": (name, data)})


def test_import_yaml_of_either_version(client, root, workspace, vehicle):
    r = upload(client, "mine.yaml", yaml.safe_dump(vehicle).encode())
    assert r.json()["spec"]["name"] == "Test Rocket" and r.json()["warnings"] == [] and r.json()["report"] == {"source": {"format": "Ember 2"}}
    old = (root / "legacy" / "configs" / "vehicles" / "atlas.yaml").read_bytes()
    r = upload(client, "atlas.yaml", old).json()
    assert r["spec"]["name"] == "Atlas" and r["report"] == {"source": {"format": "Ember 1"}}
    assert workspace.files("vehicles") == {}  # nothing is saved
    r = upload(client, "bad.yaml", b"name: x\nstages: []\n")
    assert r.status_code == 422 and r.json()["errors"][0]["path"] == "stages"
    r = upload(client, "rocket.exe", b"MZ")
    assert r.status_code == 422 and ".ork" in r.json()["detail"]


def test_import_openrocket(client):
    design = b"""<openrocket version="1.10" creator="test"><rocket><name>Hopper</name><subcomponents><stage><name>Sustainer</name><subcomponents>
        <nosecone><name>Nose</name><length>0.1</length><thickness>0.002</thickness><shape>ogive</shape><shapeparameter>1.0</shapeparameter><aftradius>0.0125</aftradius>
          <material type="bulk" density="1050.0">Polystyrene</material><finish>normal</finish></nosecone>
        <bodytube><name>Tube</name><length>0.3</length><thickness>3.0E-4</thickness><radius>0.0125</radius>
          <material type="bulk" density="680.0">Cardboard</material><finish>normal</finish></bodytube>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
    r = upload(client, "../../hopper.ork", design)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["spec"]["name"] == "Hopper" and [c["type"] for c in body["spec"]["stages"][0]["body"]] == ["nose_cone", "body_tube"]
    assert body["report"]["source"]["format"] == "OpenRocket" and isinstance(body["warnings"], list)
    r = client.post("/api/vehicles/import", files={"file": ("hopper.ork", design)}, data={"configuration": "[Z99-P]"})
    assert r.status_code == 422 and "[Z99-P]" in r.json()["detail"]
    r = upload(client, "torn.yaml", b"stages: [")
    assert r.status_code == 422 and r.json()["detail"].startswith("torn.yaml is not valid YAML at line")
    r = upload(client, "x.ork", b"not a design")
    assert r.status_code == 422 and "x.ork" in r.json()["detail"]


def test_import_cad(client, workspace, vehicle, analyze):
    """The outer skin written as STL comes back as a CAD vehicle of the same shape."""
    skin = client.post("/api/vehicles/export", json={"spec": vehicle, "format": "stl"}).content
    r = upload(client, "my rocket.stl", skin)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["spec"]["name"] == "my rocket" and body["spec"]["stages"][0]["cad"]["file"] == "cad/my rocket.stl"
    assert (workspace.folder("vehicles") / "cad" / "my rocket.stl").read_bytes() == skin
    assert {f["topic"] for f in body["report"]["findings"]} >= {"axis", "body", "fins"} and body["report"]["parts"][0]["mass"] > 0
    a = analyze(body["spec"])  # the relative name is found from the vehicles folder
    assert a["length"] == pytest.approx(0.8, rel=1e-3) and a["diameter"] == pytest.approx(0.05, rel=0.01)
    header, _ = container.decode(client.post("/api/vehicles/mesh", json={"spec": body["spec"]}).content)
    assert [set(c) for c in header["components"]] == [{"name", "type", "internal", "color", "opacity"}] and header["components"][0]["type"] == "cad_part"

    spec = body["spec"]
    part = body["report"]["parts"][0]["name"]
    spec["stages"][0]["cad"] |= {"part_masses": {part: 0.4}, "nose_direction": "+z"}
    r = client.post("/api/vehicles/cad", json={"spec": spec, "stage": 0}).json()
    assert set(r) == {"findings", "parts", "transform", "warnings"} and r["parts"][0]["mass"] == pytest.approx(0.4) and r["parts"][0]["material"] == ""
    assert "set by nose_direction" in next(f["text"] for f in r["findings"] if f["topic"] == "nose end")
    for request in ({"spec": spec, "stage": 1}, {"spec": vehicle, "stage": 0}):
        assert client.post("/api/vehicles/cad", json=request).json()["errors"][0]["path"] == "stage"

    upload(client, "my rocket.stl", skin)
    assert len(list((workspace.folder("vehicles") / "cad").iterdir())) == 1  # the same file is kept once
    assert upload(client, "broken.step", b"not a STEP file").status_code == 422
    assert len(list((workspace.folder("vehicles") / "cad").iterdir())) == 1  # only usable files are kept


def test_a_cad_file_that_crashes_the_kernel(client, vehicle):
    """One reference to an entity that is not in the file is enough for OpenCASCADE 7.9. In the server that would be the end of it."""
    step = client.post("/api/vehicles/export", json={"spec": vehicle, "format": "step"}).content
    assert client.post("/api/vehicles/import/expect").status_code == 204
    r = upload(client, "torn.step", re.sub(rb"EDGE_LOOP\('',\(#\d+", b"EDGE_LOOP('',(#999999", step, count=1))
    assert r.status_code == 422 and r.json()["detail"].startswith("torn.step cannot be read")
    assert upload(client, "whole.step", step).status_code == 200


def test_files_that_nobody_has_room_for(client, workspace, monkeypatch):
    """What a reader runs into is the fault of the file."""
    from ember_sim.studio.routes import vehicles

    for error, said in ((MemoryError("Unable to allocate 74.5 GiB"), "this takes more memory than there is"), (RecursionError(), "this is nested too deeply")):
        monkeypatch.setattr(vehicles, "import_vehicle", lambda *_, error=error: (_ for _ in ()).throw(error))
        r = upload(client, "x.yaml", b"")
        assert r.status_code == 422 and r.json()["detail"] == f"x.yaml cannot be read: {said}"
    monkeypatch.undo()
    assert "nested too deeply" in upload(client, "deep.yaml", b"[" * 100_000).json()["detail"]
    r = upload(client, "motor.eng", b";" * 10_000_001, "/api/motors/import")
    assert r.status_code == 422 and "motor.eng is larger than 10 MB" in r.json()["detail"]
    assert not workspace.folder("motors").exists()


def test_export(client, vehicle):
    r = client.post("/api/vehicles/export", json={"spec": vehicle, "format": "yaml"})
    assert r.headers["content-disposition"] == "attachment; filename*=utf-8''test-rocket.yaml"
    assert VehicleSpec.model_validate(yaml.safe_load(r.content)) == VehicleSpec.model_validate(vehicle)
    assert r.content.startswith(b"schema: ember.vehicle/2\n") and r.content.count(b"schema:") == 1

    r = client.post("/api/vehicles/export", json={"spec": vehicle, "format": "stl"})
    count = int(np.frombuffer(r.content, "<u4", 1, 80)[0])
    assert len(r.content) == 84 + 50 * count
    facets = np.frombuffer(r.content, [("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")], offset=84)
    corners = facets["corners"].astype(float)
    assert corners[..., 2].max() == pytest.approx(800.0, rel=1e-6)  # mm
    volume = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6
    assert np.pi * 25**2 * 600 < volume < np.pi * 25**2 * 800  # closed, and facing outward

    r = client.post("/api/vehicles/export", json={"spec": vehicle, "format": "step"})
    assert r.content.startswith(b"ISO-10303-21") and b"nose_cone" in r.content
    r = client.post("/api/vehicles/export", json={"spec": vehicle, "format": "ork"})
    assert r.content.startswith(b"PK")
    again = upload(client, "back.ork", r.content).json()["spec"]
    assert [c["type"] for c in again["stages"][0]["body"]] == [c["type"] for c in vehicle["stages"][0]["body"]]
    assert isinstance(json.loads(unquote(r.headers["x-ember-notes"])), list)
    r = client.post("/api/vehicles/export", json={"spec": vehicle, "format": "exe"})
    assert r.status_code == 422 and "known are yaml, step, stl, ork" in r.json()["detail"]
