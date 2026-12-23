import shutil
from pathlib import Path

import pytest
from studio_support import HOSTILE

EXAMPLES = Path(__file__).parents[2] / "configs"


@pytest.fixture
def mission(client, vehicle):
    client.post("/api/vehicles", json={"spec": vehicle})
    return {"name": "Windy hop", "vehicle": "test-rocket", "environment": {"wind": {"model": "constant", "speed": 6.0}}}


def test_life_of_a_mission(client, workspace, mission):
    assert client.get("/api/missions").json() == []
    r = client.post("/api/missions", json={"spec": mission})
    assert r.status_code == 201 and r.json()["id"] == "windy-hop"
    assert client.post("/api/missions", json={"spec": mission}).json()["id"] == "windy-hop-2"

    path = workspace.folder("missions") / "windy-hop.yaml"
    path.write_text("# How far it drifts\n# on a bad day.\n\n" + path.read_text() + "# the end\n")
    spec = client.get("/api/missions/windy-hop").json()["spec"]
    assert spec["environment"]["wind"]["speed"] == 6.0 and spec["launch"]["mode"] == "rail"  # with everything the file leaves out
    spec["flights"] = 50
    assert client.put("/api/missions/windy-hop", json={"spec": spec}).json() == {"id": "windy-hop", "spec": spec}
    assert client.get("/api/missions/windy-hop").json() == {"id": "windy-hop", "spec": spec}
    row = client.get("/api/missions").json()[0]
    assert {k: row[k] for k in ("id", "name", "description", "vehicle", "flights")} == {
        "id": "windy-hop", "name": "Windy hop", "description": "How far it drifts on a bad day.", "vehicle": "test-rocket", "flights": 50}
    assert "rail" not in path.read_text()  # defaults stay out of the file

    assert client.delete("/api/missions/windy-hop").status_code == 200
    assert client.get("/api/missions/windy-hop").status_code == 404
    assert len(list((workspace.root / ".trash").iterdir())) == 1


def test_mistakes(client, workspace, mission):
    mission["environment"]["wind"]["speed"] = -1
    for r in (client.post("/api/missions", json={"spec": mission}), client.put("/api/missions/x", json={"spec": mission})):
        assert r.status_code == 422 and r.json()["errors"][0]["path"] == "environment.wind.speed"
    assert workspace.files("missions") == {}
    workspace.save("missions", "broken", b"vehicle: test-rocket\nflights: none\n")
    workspace.save("missions", "no yaml", b"a: [\n")
    broken, no_yaml = client.get("/api/missions").json()
    assert broken["error"].startswith("flights:") and "not valid YAML" in no_yaml["error"]
    assert client.get("/api/missions/broken").status_code == 422
    for name in filter(None, HOSTILE):
        assert client.post("/api/missions", json={"spec": {"vehicle": "x"}, "id": name}).json()["errors"][0]["path"] == "id"


def test_names_in_a_file_are_understood_wherever_it_is(client, workspace, mission):
    """The command line starts from the folder of the mission, the browser from the workspace."""
    (workspace.root / "policies").mkdir()
    (workspace.root / "policies" / "best.pt").touch()
    workspace.save("missions", "learned", b"vehicle: ../vehicles/test-rocket.yaml\ncontroller: {type: policy, checkpoint: ../../policies/best.pt}\n")
    spec = client.get("/api/missions/learned").json()["spec"]
    assert spec["vehicle"] == "test-rocket" and spec["controller"]["checkpoint"] == str(workspace.root / "policies" / "best.pt")
    workspace.save("missions", "lost", b"vehicle: nowhere.yaml\n")
    assert client.get("/api/missions/lost").json()["spec"]["vehicle"] == "nowhere.yaml"


def test_the_examples_are_listed(client, workspace):
    shutil.copytree(EXAMPLES, workspace.root / "configs")
    rows = client.get("/api/missions").json()
    vehicles = {v["id"] for v in client.get("/api/vehicles").json()}
    assert len(rows) >= 4 and all("error" not in r and r["description"] and r["vehicle"] in vehicles for r in rows)
