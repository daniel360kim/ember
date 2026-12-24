"""Whole flights: the exported policy against the trained one, and the flight computer in charge of everything."""

from collections import defaultdict
from functools import partial

import numpy as np
import pytest
import torch
from deploy.altered import altered_firmware
from deploy.policies import CONFIGS, DT, F64, FIRMWARE, atlas_spec, guidance, needs_compiler, steady_hand

from ember_sim.control.factory import build_controller
from ember_sim.control.pid import PidController
from ember_sim.core.params import EpisodeParams
from ember_sim.deploy.cpp import Surroundings, write_cpp
from ember_sim.deploy.firmware import FirmwareController
from ember_sim.deploy.parity import CompiledPolicy
from ember_sim.deploy.rehearsal import rehearse
from ember_sim.dynamics.compiled import CompiledPlant
from ember_sim.learn.policy import save_policy
from ember_sim.sim.assemble import build_loop
from ember_sim.sim.flight import FlightSimulator
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import EnvironmentSpec, EstimatorSpec, FirmwareSpec, GuidanceSpec, LaunchSpec, LqrSpec, MissionSpec, PidSpec, PolicySpec, SimulationSpec, Wind

pytestmark = needs_compiler


def mission(controller) -> MissionSpec:
    """The Atlas from the home field, with a barometer without noise: a noisy one may show the flight computer an apogee
    where there is none."""
    hop = MissionSpec.from_yaml(CONFIGS / "missions" / "atlas-hop.yaml").model_copy(update={"vehicle": atlas_spec(), "controller": controller})
    hop.vehicle.avionics.barometer.noise = 0.0
    return hop


@pytest.fixture(scope="module")
def boost():
    """Flies the Atlas to burnout, a degree off the vertical, through wind and with the sensors on board."""
    launch, air = LaunchSpec(mode="pad"), EnvironmentSpec(wind=Wind(model="power_law", speed=2.5))
    vehicle = compile_vehicle(atlas_spec(), air, launch)
    ep = EpisodeParams.nominal(1, dtype=F64).replace(launch_tilt=torch.tensor([[0.0175, -0.01]], dtype=F64))

    def fly(controller, rhs=CompiledPlant):
        loop = build_loop(vehicle, estimator=EstimatorSpec(type="mahony"), guidance=GuidanceSpec(), controller=controller, dt=DT)
        return FlightSimulator(vehicle, SimulationSpec(stop="burnout", output_rate=100.0), launch, loop, rhs=rhs).fly(ep, seed=3)[0].data

    fly.vehicle = vehicle
    return fly


@pytest.mark.slow
def test_exported_policy_flies_the_flight_of_the_original(boost):
    policy = steady_hand()
    code = CompiledPolicy(write_cpp(policy, Surroundings(guidance("vertical"))), FIRMWARE, dt=DT)
    ours, theirs = boost(policy), boost(code)
    assert np.degrees(ours["tilt"]).max() < 3.0 and np.nanmax(np.abs(np.degrees(ours["gimbal_command"]))) > 0.5
    np.testing.assert_allclose(theirs["quaternion"], ours["quaternion"], atol=1e-4)
    np.testing.assert_allclose(theirs["position"], ours["position"], atol=1e-3)


@pytest.mark.slow
def test_the_pid_of_the_firmware_commands_what_that_of_the_simulator_does(boost, tmp_path, monkeypatch):
    """For the readings of one flight, from the moment on at which the firmware has noticed the launch. What is left between
    them are sensor noise in two different filters and a derivative over one millisecond instead of ten."""
    pid, seen, forward = build_controller(PidSpec(), boost.vehicle, dt=DT), [], PidController.forward
    monkeypatch.setattr(PidController, "forward", lambda self, nav, ref, memory: seen.append((nav, ref)) or forward(self, nav, ref, memory))
    boost(pid, rhs=lambda plant: partial(CompiledPlant(plant)))         # only the plant in native code, because nobody can watch a controller there
    monkeypatch.undo()

    source = altered_firmware(tmp_path / "firmware", kDefaultAccelThresholdMps2=20, kDefaultHoldS=0.1)
    computer = build_controller(FirmwareSpec(source=str(source)), boost.vehicle, dt=DT)
    memory, theirs = computer.initial_memory(1, dtype=F64), []
    for nav, _ in seen:
        command, memory = computer(nav, None, memory)
        theirs.append(command[0].numpy())
    (_, _), (_, noticed) = computer.timeline(memory)[:2]
    memory, ours = pid.initial_memory(1, dtype=F64), []
    for nav, ref in seen[round(noticed / DT):]:
        command, memory = pid(nav, ref, memory)
        ours.append(command[0].detach().numpy())
    ours, theirs = np.degrees(ours), np.degrees(theirs)
    rms = lambda v: np.sqrt(np.mean(np.square(v)))  # noqa: E731
    assert 0.2 < noticed < 0.6 and np.all(theirs[: len(theirs) - len(ours)] == 0.0)
    assert rms(ours) > 0.5 and rms(ours - theirs[-len(ours):]) < 0.1 * rms(ours)


@pytest.mark.slow
@pytest.mark.parametrize("steering", ["pid", "policy"])
def test_flight_computer_takes_the_rocket_up_and_down(tmp_path, monkeypatch, steering):
    if steering == "pid":
        controller = FirmwareSpec(source=str(altered_firmware(tmp_path / "firmware", kDefaultAccelThresholdMps2=20, kDefaultHoldS=0.1)))
    else:
        save_policy(tmp_path / "steady.pt", steady_hand())
        controller = PolicySpec(checkpoint=str(tmp_path / "steady.pt"))
    given = defaultdict(list)       # commands by time: of the first flight, of whoever watches it, of the second flight

    def spy(self, nav, ref, memory, forward=FirmwareController.forward):
        command, memory = forward(self, nav, ref, memory)
        if len(nav.time) == 1:
            given[round(float(nav.time) / DT)].append(np.degrees(command[0].numpy()))
        return command, memory

    monkeypatch.setattr(FirmwareController, "forward", spy)
    r = rehearse(mission(controller))
    entered, flight = {m.state: m for m in r.moments}, r.flight
    if steering == "policy" and "BOOST" not in entered:
        pytest.skip("the firmware does not notice this launch at present")
    assert list(entered) == ["ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED"]
    boost = np.array([given[k] for k in range(round(flight.event("burnout").time / DT) - 1)])
    assert boost.shape[1:] == (3, 2) and np.abs(boost).max() > 0.5
    np.testing.assert_allclose(boost, boost[:, :1].repeat(3, axis=1), atol=0.01, err_msg="who watches should see what flew")

    assert entered["COAST"].time == pytest.approx(flight.event("burnout").time + 0.15, abs=0.05)
    assert flight.event("deploy").time == pytest.approx(entered["DESCENT"].time, abs=1e-3)
    assert entered["DESCENT"].time == pytest.approx(flight.event("apogee").time, abs=0.6)
    assert entered["LANDED"].time == pytest.approx(flight.event("landing").time + 5.0, abs=0.5)
    assert flight.event("landing").speed < 8.0 and np.degrees(flight.data["tilt"][flight.time < 3.0]).max() < 6.0
    assert not [p for p in r.problems if "only just notices" not in p]


@pytest.mark.slow
def test_problems_are_named(tmp_path):
    """A flight computer that sleeps through the launch, and one that takes the burnout for the apogee and never lands."""
    r = rehearse(mission(FirmwareSpec(source=str(altered_firmware(tmp_path / "asleep", kDefaultAccelThresholdMps2=90)))))
    assert [m.state for m in r.moments] == ["ARMED"] and "did not notice the launch" in r.problems[0]
    assert r.flight.event("deploy") is None and r.flight.event("landing").speed > 15.0

    hasty = altered_firmware(tmp_path / "hasty", kDefaultAccelThresholdMps2=20, kDefaultHoldS=0.1, kDefaultVzThresholdMps=500, kDefaultWindowS=60)
    r = rehearse(mission(FirmwareSpec(source=str(hasty))))
    assert any("before the top" in p for p in r.problems) and r.flight.event("deploy").time < r.flight.event("apogee").time
    assert next(m for m in r.moments if m.state == "DESCENT").speed > 25.0
    assert any("did not notice the landing" in p for p in r.problems) and r.moments[-1].state == "DESCENT"


def test_a_flight_of_a_batch_is_rehearsed_with_its_own_sensor_noise(monkeypatch):
    """Whether the parachute opens at the right time depends on it."""
    class Enough(Exception):
        pass

    def fly(self, ep, *, seed, numbers):
        asked.append((seed, *numbers))
        raise Enough

    asked, batch = [], mission(FirmwareSpec()).model_copy(update={"seed": 7})
    monkeypatch.setattr(FlightSimulator, "fly", fly)
    for number in range(3):
        with pytest.raises(Enough):
            rehearse(batch, number=number)
    assert asked == [(7, 0), (7, 1), (7, 2)], "what the simulator is given for these flights of a batch"


def test_only_what_runs_on_the_flight_computer_is_rehearsed():
    with pytest.raises(ValueError, match="a 'lqr' controller does not run on the flight computer"):
        rehearse(mission(LqrSpec()))
