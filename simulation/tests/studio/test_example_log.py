"""The example log: what it says of itself, and whether its instruments show the flight that it was made of.

Most tests put a formula in the place of the simulator. The slow ones at the end fly, and calibrate with what comes out.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ember_sim.core.constants import G0
from ember_sim.sim import mission
from ember_sim.sim.result import Flight, FlightEvent
from ember_sim.spec import CalibrationSpec, VehicleSpec
from ember_sim.studio.example_log import ExampleSpec, example_log, simulated
from ember_sim.sysid.calibrate import calibrate
from ember_sim.sysid.flightlog import read_log

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
BURN, TOP = 2.0, 2.0 + 60.0 / G0


def vehicle(name):
    return VehicleSpec.from_yaml(CONFIGS / "vehicles" / f"{name}.yaml")


def flight(rate, *events):
    """Pushed with 30 m/s^2 for two seconds, up to the top without air, then under a parachute. It leans by 0.1 rad about x, and rolls."""
    time = np.arange(0.0, 12.0, 1.0 / rate)
    boost, coast = np.minimum(time, BURN), np.clip(time - BURN, 0.0, TOP - BURN)
    altitude = np.where(time < TOP, 15.0 * boost**2 + 60.0 * coast - 0.5 * G0 * coast**2, 243.0 - 5.0 * (time - TOP))
    up = np.select([time == 0.0, time < BURN, time < TOP], [0.0, 30.0, -G0], 0.0)
    zero = np.zeros_like(time)
    lean = np.full_like(time, 0.05)
    data = {
        "altitude": altitude, "pressure": 101325.0 * (1.0 - altitude / 44330.77) ** 5.25588, "acceleration": np.column_stack([zero, zero, up]),
        "quaternion": np.column_stack([np.sin(lean), zero, zero, np.cos(lean)]), "omega": np.column_stack([zero, zero, zero]),
        "gimbal_command": np.column_stack([0.02 * np.sin(3.0 * time), 0.01 * np.cos(2.0 * time)]) * (time < BURN)[:, None],
    }
    marks = {"liftoff": 0.05, "burnout": BURN, "apogee": TOP, "deploy": TOP + 0.5, "landing": 11.9}
    return Flight(time, data, [FlightEvent(name, marks.get(name, 0.5), 0.0, 0.0) for name in events or marks], {})


@pytest.fixture
def flown(monkeypatch):
    """The missions that were flown, each of them by formula."""
    missions = []

    def run_mission(spec, base_dir=None):
        missions.append(spec)
        return SimpleNamespace(nominal=flight(spec.simulation.output_rate))

    monkeypatch.setattr(mission, "run_mission", run_mission)
    return missions


def written(tmp_path, log):
    path = tmp_path / log.name
    path.write_bytes(log.data)
    return path


def test_an_altimeter_shows_the_flight(flown, tmp_path):
    path = written(tmp_path, example_log(ExampleSpec(vehicle=vehicle("sparrow"))))
    assert path.name == "Sparrow simulated.csv" and flown[0].controller.type == "none"
    assert path.read_text().startswith("# Not a real flight.")
    label = simulated(path)
    assert label["vehicle"] == "Sparrow" and {n: d.low for n, d in flown[0].dispersions.parameters.items()} == label["parameters"] and "gimbal_bias" not in label["parameters"]
    log = read_log(path)
    altitude, force = log.signals["altitude"], log.signals["specific_force.z"]
    assert altitude.value.max() == pytest.approx(243.5, abs=2.0), "feet are read back as metres"
    assert log.liftoff.time == pytest.approx(2.0, abs=0.1), "two seconds on the pad come first"
    assert force.value[force.time < 1.9].mean() == pytest.approx(G0 * math.cos(0.1), abs=0.05)
    assert force.value[(force.time > 2.2) & (force.time < 3.8)].mean() == pytest.approx((30.0 + G0) * math.cos(0.1), abs=0.1)


def test_a_flight_computer_shows_the_flight(flown, tmp_path):
    atlas = vehicle("atlas").model_copy(update={"name": "ELSA/2"})
    path = written(tmp_path, example_log(ExampleSpec(vehicle=atlas)))
    assert path.name == "ELSA_2 simulated.bin" and flown[0].controller.type == "pid" and flown[0].estimator.type == "mahony" and len(flown) == 1
    assert simulated(path)["vehicle"] == "ELSA/2" and "gimbal_gain" in simulated(path)["parameters"]
    label = path.read_bytes().split(b"\n")[-2]
    assert label.startswith(b"ember.simulated: ") and b"EL" not in label, "the reader would take that for another record"
    log = read_log(path)
    assert log.liftoff.time == pytest.approx(62.0, abs=0.1), "on a clock that began when it was switched on"
    since = log.signals["gimbal_command.x"].time - 62.0
    burning = (since > 0.1) & (since < 1.9)
    assert log.signals["gimbal_command.x"].value[burning] == pytest.approx(0.02 * np.sin(3.0 * since[burning]), abs=5e-4)
    assert log.signals["gimbal_command.y"].value[burning] == pytest.approx(0.01 * np.cos(2.0 * since[burning]), abs=5e-4)
    # The filter only knows the way up from an accelerometer, and that lies by more than a lean of 0.1 rad while the motor pushes.
    assert log.signals["quaternion.x"].value[since < 0.0] == pytest.approx(math.sin(0.05), abs=0.01)
    assert [name for name, _ in log.states] == ["ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED"]


def test_gains_that_do_not_hold_it_are_replaced(monkeypatch):
    controllers = []

    def run_mission(spec, base_dir=None):
        controllers.append(spec.controller.type)
        return SimpleNamespace(nominal=flight(100.0, "liftoff", "lost_control", "burnout") if spec.controller.type == "pid" else flight(100.0))

    monkeypatch.setattr(mission, "run_mission", run_mission)
    example_log(ExampleSpec(vehicle=vehicle("atlas")))
    assert controllers == ["pid", "lqr"]


def test_what_never_leaves_the_pad_is_no_example(monkeypatch):
    monkeypatch.setattr(mission, "run_mission", lambda spec, base_dir=None: SimpleNamespace(nominal=flight(50.0, "landing")))
    with pytest.raises(ValueError, match="Sparrow does not leave the pad"):
        example_log(ExampleSpec(vehicle=vehicle("sparrow")))


@pytest.mark.parametrize("content", [b"Time (s),Altitude (m)\n0,1\n", b"", b"# ember.simulated: {broken\n", b"# ember.simulated: {\"vehicle\": 3}\n", b"# ember.simulated: [1]\n"])
def test_other_logs_make_no_claim(tmp_path, content):
    (tmp_path / "log.csv").write_bytes(content)
    assert simulated(tmp_path / "log.csv") is None


@pytest.mark.slow
@pytest.mark.parametrize("name, parameters", [
    ("sparrow", ["thrust_scale", "burn_time_scale", "ca_scale"]),
    ("atlas", ["thrust_scale", "burn_time_scale", "gimbal_bias", "gimbal_gain"]),
])
def test_a_calibration_finds_what_was_put_in(tmp_path, name, parameters):
    torch.set_num_threads(1)
    path = written(tmp_path, example_log(ExampleSpec(vehicle=vehicle(name))))
    result = calibrate(CalibrationSpec(vehicle=vehicle(name), log=str(path), parameters=parameters))
    truth = simulated(path)["parameters"]
    for e in result.estimates:
        parameter, _, component = e.unknown.name.partition(".")
        put_in = truth[parameter][{"x": 0, "y": 1}[component]] if component else truth[parameter]
        assert abs(e.value - put_in) < 3.0 * e.deviation, f"{e.unknown.name} is {e.value:.4f} ± {e.deviation:.4f}, but {put_in} was put in: {json.dumps(truth)}"
