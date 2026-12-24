"""The files in configs/studies: the command that each of them shows takes it, and what it names is there."""

import re
from pathlib import Path

import pytest

from ember_sim.optimize.design import Study
from ember_sim.studio.configs import load_job
from ember_sim.studio.example_log import simulated
from ember_sim.sysid.flightlog import read_log

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
COMMAND = re.compile(r"^# +ember (\w+) configs/(\S+)$", re.M)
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
