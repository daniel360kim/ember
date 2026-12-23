"""Vehicle files of the v1 prototype."""

import pytest
import yaml

from ember_sim.geometry import build_geometry
from ember_sim.io.v1_yaml import load_v1, load_vehicle
from ember_sim.spec.vehicle import ThrustCurve


@pytest.fixture
def v1_file(root):
    return root / "legacy" / "configs" / "vehicles" / "atlas.yaml"


def test_v1_files_load_and_keep_what_has_no_place(v1_file):
    old = load_v1(v1_file)
    assert load_vehicle(v1_file) == old and old.name == "Atlas"
    raw = yaml.safe_load(v1_file.read_text())
    assert old.metadata["v1"] == {"aero": raw["aero"], "cp": raw["cp"]}


def test_numbers_land_where_v1_had_them(v1_file):
    raw = yaml.safe_load(v1_file.read_text())
    stage = load_v1(v1_file).stages[0]
    mount, airframe = stage.motors[0], build_geometry([stage]).airframe
    assert airframe.mass == raw["vehicle_mass_dry"] and airframe.cg[2] == raw["cg_airframe"]["z"]
    assert [airframe.inertia[i, i] for i in range(3)] == list(raw["mmoi_airframe"].values())
    assert mount.station + raw["motor"]["length"] / 2 == pytest.approx(raw["motor"]["location"]["z"])
    assert (mount.gimbal.model, mount.gimbal.time_constant, mount.gimbal.rate_limit_deg_s) == ("first_order", raw["gimbal"]["tau"], None)
    assert [c.diameter for c in stage.body] == [2 * raw["nose_cone"]["radius"], 2 * raw["body_tube"]["radius"]]


def test_a_changed_motor_keeps_its_numbers(v1_file, tmp_path):
    raw = yaml.safe_load(v1_file.read_text())
    raw["motor"].update(total_mass=0.110, total_impulse=45.0, location={"x": 0.01, "y": 0.0, "z": 0.05})
    (tmp_path / "rocket.yaml").write_text(yaml.safe_dump(raw))
    mount = load_v1(tmp_path / "rocket.yaml").stages[0].motors[0]
    motor = mount.motor
    assert isinstance(motor, ThrustCurve) and (motor.total_mass, motor.propellant_mass, motor.burn) == (0.110, 0.060, "end")
    impulse = sum((a + b) / 2 * (t1 - t0) for a, b, t0, t1 in zip(motor.thrust, motor.thrust[1:], motor.time, motor.time[1:]))
    assert impulse == pytest.approx(45.0, rel=1e-6)
    assert mount.positions == [(0.01, 0.0)] and mount.station == pytest.approx(0.05 - 0.057)


@pytest.mark.parametrize("text, problem", [
    ("name: Rocket\n", "neither 'stages'"),
    ("- 1\n- 2\n", "expected named fields"),
    ("vehicle_mass_dry: 1.0\n", "lacks the field 'nose_cone'"),
])
def test_other_files_are_refused(tmp_path, text, problem):
    (tmp_path / "x.yaml").write_text(text)
    with pytest.raises(ValueError, match=problem):
        load_vehicle(tmp_path / "x.yaml")
