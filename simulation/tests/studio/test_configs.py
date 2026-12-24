import copy

import pytest
import yaml

from ember_sim.spec import MissionSpec, VehicleSpec
from ember_sim.studio.configs import ConfigError, load_job, read_document, read_vehicle, set_value, validate


def failure(model, document):
    with pytest.raises(ConfigError) as e:
        validate(model, document)
    return {x["path"]: x["message"] for x in e.value.errors}, e.value.detail


def test_errors_point_into_the_document(vehicle):
    v = vehicle
    v["stages"][0]["body"][1]["length"] = -1
    v["stages"][0]["parts"] = [
        {"type": "mass", "mass": 0.1, "length": -1},  # the tag of this part is also the name of a field
        {"type": "mass"},
        {"type": "wing"},
        {"type": "fin_set", "material": "unobtanium"},
    ]
    v["wings"] = 2
    errors, detail = failure(VehicleSpec, v)
    assert set(errors) == {f"stages.0.{p}" for p in ("body.1.length", "parts.0.length", "parts.1.mass", "parts.2", "parts.3.material")} | {"wings"}
    assert errors["stages.0.body.1.length"] == "Input should be greater than 0"
    assert errors["stages.0.parts.1.mass"] == "Field required"
    assert errors["stages.0.parts.3.material"].startswith("unknown material 'unobtanium'")
    assert detail == "stages.0.body.1.length: Input should be greater than 0 (and 5 more)"


def test_only_the_alternative_that_was_meant_is_reported(vehicle):
    v = copy.deepcopy(vehicle)
    v["stages"][0]["body"][0]["diameter"] = 0
    errors, _ = failure(MissionSpec, {"vehicle": v, "controller": {"type": "pid", "kp": -1}})
    assert set(errors) == {"vehicle.stages.0.body.0.diameter", "controller.kp"}  # and not "vehicle should be a string"
    v = copy.deepcopy(vehicle)
    v["stages"][0]["motors"][0]["motor"] = {"kind": "curve", "time": [0, 1], "thrust": [5], "propellant_mass": 0.1, "total_mass": 0.2, "diameter": 0.03, "length": 0.1}
    errors, _ = failure(VehicleSpec, v)
    assert errors == {"stages.0.motors.0.motor": "time and thrust need the same length, at least 2"}
    assert failure(MissionSpec, {})[0] == {"vehicle": "Field required"}
    assert "vehicle" in failure(MissionSpec, {"vehicle": 5})[0]


def test_unreadable_files(tmp_path):
    with pytest.raises(ConfigError, match="cannot read .*nope.yaml: No such file"):
        read_document(tmp_path / "nope.yaml")
    (tmp_path / "bad.yaml").write_text("name: x\nstages: [1, 2\nother: 3\n")
    with pytest.raises(ConfigError, match=r"not valid YAML at line 3"):
        read_document(tmp_path / "bad.yaml")
    (tmp_path / "list.yaml").write_text("- 1\n")
    with pytest.raises(ConfigError, match="not list"):
        read_document(tmp_path / "list.yaml")


def test_set_value():
    d = {"a": {"b": [1, {"c": 2}]}, "none": None}
    set_value(d, "a.b.1.c", 3)
    set_value(d, "none.x", 4)
    set_value(d, "new.deep", 5)
    assert d == {"a": {"b": [1, {"c": 3}]}, "none": {"x": 4}, "new": {"deep": 5}}
    with pytest.raises(ConfigError, match="a.b has 2 entries"):
        set_value(d, "a.b.7", 0)
    with pytest.raises(ConfigError, match="new.deep is a single value"):
        set_value(d, "new.deep.er", 0)


@pytest.fixture
def mission(tmp_path, vehicle):
    """A mission file in a workspace, whose vehicle uses a CAD file next to it."""
    v = {"name": "cad", "stages": [{"cad": {"file": "parts/body.step"}, "motors": vehicle["stages"][0]["motors"]}]}
    vehicles, missions = tmp_path / "configs" / "vehicles", tmp_path / "configs" / "missions"
    (vehicles / "parts").mkdir(parents=True)
    missions.mkdir()
    (vehicles / "parts" / "body.step").touch()
    (vehicles / "cad.yaml").write_text(yaml.safe_dump(v))
    (vehicles / "plain.yaml").write_text(yaml.safe_dump(vehicle))
    (missions / "hop.yaml").write_text("name: hop\nvehicle: cad\nsimulation: {t_max: 30}\n")
    return missions / "hop.yaml"


def test_a_job_no_longer_depends_on_its_files(mission):
    spec = load_job("flight", mission)
    assert spec.name == "hop" and spec.simulation.t_max == 30
    assert spec.vehicle.name == "cad"
    assert spec.vehicle.stages[0].cad.file == str(mission.parent.parent / "vehicles" / "parts" / "body.step")


def test_overrides(mission):
    spec = load_job("flight", mission, [
        "flights=20", "vehicle=../vehicles/plain.yaml", "vehicle.stages.0.body.1.length=0.7", "controller={type: lqr, knots: 10}", "simulation.rtol=1e-5",
    ])
    assert spec.flights == 20 and spec.vehicle.name == "Test Rocket" and spec.vehicle.stages[0].body[1].length == 0.7
    assert spec.controller.knots == 10 and spec.simulation.rtol == 1e-5
    with pytest.raises(ConfigError, match="flights: Input should be greater"):
        load_job("flight", mission, ["flights=0"])
    with pytest.raises(ConfigError, match="expected key.path=value"):
        load_job("flight", mission, ["flights"])


def test_mistakes_in_the_vehicle_file_name_that_file(mission):
    (mission.parent.parent / "vehicles" / "cad.yaml").write_text("name: cad\nstages: []\n")
    with pytest.raises(ConfigError, match=r"vehicles.cad.yaml: stages: ") as e:
        load_job("flight", mission)
    assert e.value.errors[0]["path"] == "vehicle.stages"
    with pytest.raises(ConfigError, match="vehicle: no file 'other'"):
        load_job("flight", mission, ["vehicle=other"])


def test_vehicle_files_of_the_first_version_still_load(root):
    vehicle = read_vehicle(root / "legacy" / "configs" / "vehicles" / "atlas.yaml")
    assert vehicle.name == "Atlas" and vehicle.stages[0].motors[0].gimbal.limit_deg == 5


def test_other_yaml_files_are_refused(tmp_path):
    (tmp_path / "x.yaml").write_text("colour: red\n")
    with pytest.raises(ConfigError, match="not a vehicle file"):
        read_vehicle(tmp_path / "x.yaml")
