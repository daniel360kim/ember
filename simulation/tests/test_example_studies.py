"""The files in configs/studies: the command that each of them shows takes it, and what it names is there."""

import re
from pathlib import Path

import numpy as np
import pytest

from ember_sim.optimize.design import Study
from ember_sim.studio.configs import load_job
from ember_sim.studio.example_log import example_for, simulated
from ember_sim.sysid.flightlog import apogee_time, noise_level, read_log

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
COMMAND = re.compile(r"^# +ember (\w+) configs/(\S+)$", re.M)
REMAKE = "python tools/example_logs.py"
VARIABLES = {"sparrow-fins": ["fins span", "fins root chord", "fins sweep"], "atlas-wind": ["airframe length", "battery placement offset"]}


@pytest.mark.parametrize("path", sorted((CONFIGS / "studies").glob("*.yaml")), ids=lambda path: path.stem)
def test_the_command_in_an_example_takes_it(path):
    command, file = COMMAND.search(path.read_text()).groups()
    assert CONFIGS / file == path
    spec = load_job(command, path)
    assert not isinstance(spec.vehicle, str), "a study named like a vehicle would be read in its place"
    if command == "calibrate":
        log = read_log(Path(spec.log), spec.columns, spec.scales, spec.time_offset)
        assert log.liftoff is not None and simulated(Path(spec.log))["vehicle"] == spec.vehicle.name, "nobody shall take it for a real flight"
        assert set(p.split(".")[0] for p in spec.parameters) <= simulated(Path(spec.log))["parameters"].keys(), "it asks for what was put in"
    if command == "optimize":
        assert [v.label for v in Study(spec).bench.variables] == VARIABLES[path.stem], "a path counts parts, and leads to another one when somebody adds one"


@pytest.mark.parametrize("study", ["sparrow-calibration", "atlas-calibration"])
def test_an_example_log_is_a_flight_of_this_simulator(study, tmp_path):
    """What was put in is what a calibration should find, but only by the simulator that made the log. Whoever changes that has to make the logs again."""
    path = CONFIGS / "studies" / f"{study}.yaml"
    spec = load_job("calibrate", path)
    assert f"#     {REMAKE}\n" in path.read_text()
    again = tmp_path / Path(spec.log).name
    again.write_bytes(example_for(spec).data)
    assert simulated(again) == simulated(Path(spec.log))
    kept, now = read_log(Path(spec.log)).signals, read_log(again).signals
    for name in ("altitude", "specific_force.z"):
        climb = kept[name].between(0.0, min(apogee_time(kept), apogee_time(now)))
        off = np.interp(climb.time, now[name].time, now[name].value) - climb.value
        # Two draws of the same noise differ by 1.4 times its size.
        assert np.sqrt(np.mean(off**2)) < 2.0 * noise_level(kept[name]), f"{name} is {np.abs(off).max():.2g} off at most; make the logs again with {REMAKE}"
