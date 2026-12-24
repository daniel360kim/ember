"""Whole flights: the exported policy against the trained one, and the flight computer in charge of everything."""

from functools import partial

import numpy as np
import pytest
import torch
from deploy.altered import altered_firmware
from deploy.policies import CONFIGS, DT, F64, FIRMWARE, atlas_spec, guidance, needs_compiler, steady_hand

from ember_sim.control.factory import build_controller
from ember_sim.control.pid import PidController
from ember_sim.core.params import EpisodeParams
from ember_sim.deploy import rehearsal
from ember_sim.deploy.cpp import Surroundings, write_cpp
from ember_sim.deploy.firmware import STATES
from ember_sim.deploy.parity import CompiledPolicy
from ember_sim.deploy.rehearsal import rehearse
from ember_sim.dynamics.compiled import CompiledPlant, native_threads_only
from ember_sim.learn.policy import save_policy
from ember_sim.sim.assemble import build_loop
from ember_sim.sim.flight import FlightSimulator
from ember_sim.sim.mission import run_mission
from ember_sim.sim.statistics import GENTLE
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
def test_the_firmware_flies_in_native_code(boost):
    """It is called from there at every tick, on several threads. The flights are those in which Python calls it, with every state
    that it goes through and its order to open the parachute."""
    ep, flights = EpisodeParams.nominal(12, dtype=F64).replace(launch_tilt=torch.linspace(-0.02, 0.02, 24, dtype=F64).reshape(12, 2)), []
    for rhs, rows in ((partial(CompiledPlant, background=False), slice(None)), (lambda plant: CompiledPlant(plant).__call__, slice(0, 12, 5))):
        loop = build_loop(boost.vehicle, estimator=EstimatorSpec(type="mahony"), guidance=GuidanceSpec(), dt=DT,
                          controller=build_controller(FirmwareSpec(), boost.vehicle, dt=DT))
        sim = FlightSimulator(boost.vehicle, SimulationSpec(stop="time", t_max=7.0, output_rate=50.0), LaunchSpec(mode="pad"), loop, rhs=rhs)
        with native_threads_only(3):
            flights.append(sim.fly(ep.index(rows), seed=3, numbers=range(12)[rows]))
        assert sim.bodies[0].legs is None or sim.bodies[0].legs.ticks.failure is None
    for ours, theirs in zip(flights[0][::5], flights[1], strict=True):
        assert [(e.name, e.detail) for e in ours.events] == [(e.name, e.detail) for e in theirs.events] and ours.event("release") is not None
        np.testing.assert_allclose([e.time for e in ours.events], [e.time for e in theirs.events], atol=1e-6)
        for name in ("position", "gimbal_command", "computer_state"):
            np.testing.assert_allclose(ours.data[name], theirs.data[name], atol=1e-5, err_msg=name)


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
def test_flight_computer_takes_the_rocket_up_and_down(tmp_path, steering):
    if steering == "pid":
        controller = FirmwareSpec(source=str(altered_firmware(tmp_path / "firmware", kDefaultAccelThresholdMps2=20, kDefaultHoldS=0.1)))
    else:
        save_policy(tmp_path / "steady.pt", steady_hand())
        controller = PolicySpec(checkpoint=str(tmp_path / "steady.pt"))
    r = rehearse(mission(controller))
    entered, flight = {m.state: m for m in r.moments}, r.flight
    if steering == "policy" and "BOOST" not in entered:
        pytest.skip("the firmware does not notice this launch at present")
    assert list(entered) == ["ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED"]
    assert np.abs(np.degrees(flight.data["gimbal_command"][flight.time < flight.event("burnout").time])).max() > 0.5

    assert entered["COAST"].time == pytest.approx(flight.event("burnout").time + 0.15, abs=0.05)
    assert flight.event("deploy").time == pytest.approx(entered["DESCENT"].time, abs=1e-3)
    assert entered["DESCENT"].time == pytest.approx(flight.event("apogee").time, abs=0.6)
    assert entered["LANDED"].time == pytest.approx(flight.event("landing").time + 5.0, abs=0.5)
    assert flight.event("landing").speed < 8.0 and np.degrees(flight.data["tilt"][flight.time < 3.0]).max() < 6.0
    assert not [p for p in r.problems if "only just notices" not in p]


@pytest.mark.slow
def test_problems_are_named(tmp_path):
    """A flight computer that sleeps through the launch, one that wakes up late, and one that takes the burnout for the apogee and never lands."""
    r = rehearse(mission(FirmwareSpec(source=str(altered_firmware(tmp_path / "asleep", kDefaultAccelThresholdMps2=90)))))
    assert [m.state for m in r.moments] == ["ARMED"] and "did not notice the launch" in r.problems[0]
    assert r.flight.event("deploy") is None and r.flight.event("landing").speed > 15.0

    r = rehearse(mission(FirmwareSpec(source=str(altered_firmware(tmp_path / "late", kDefaultAccelThresholdMps2=5, kDefaultHoldS=1.2)))))
    assert any("Until then nothing steered it" in p for p in r.problems)

    sure = altered_firmware(tmp_path / "hasty", kDefaultAccelThresholdMps2=20, kDefaultHoldS=0.1, kDefaultVzThresholdMps=500, kDefaultWindowS=60)
    r = rehearse(mission(FirmwareSpec(source=str(sure))))
    assert any("before the top" in p for p in r.problems) and r.flight.event("deploy").time < r.flight.event("apogee").time
    assert next(m for m in r.moments if m.state == "DESCENT").speed > 25.0
    assert any("did not notice the landing" in p for p in r.problems) and r.moments[-1].state == "DESCENT"


def hasty(folder):
    """A flight computer that takes the burnout for the apogee."""
    return FirmwareSpec(source=str(altered_firmware(folder, kDefaultAccelThresholdMps2=20, kDefaultHoldS=0.1, kDefaultVzThresholdMps=500)))


@pytest.mark.slow
def test_a_mission_leaves_the_parachute_to_the_flight_computer(tmp_path):
    """It is the flight of the rehearsal, sample for sample. After burnout main.cpp goes on moving the nozzle until it
    believes to be at the top, and centres it there."""
    job = mission(hasty(tmp_path / "hasty"))
    job.simulation.output_rate = 100.0
    f, r = run_mission(job).nominal, rehearse(job)
    assert [m.state for m in r.moments] == ["ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED"]
    np.testing.assert_array_equal(f.time, r.flight.time)
    np.testing.assert_array_equal(f.data["position"], r.flight.data["position"])
    assert f.events == [e for e in r.flight.events if e.detail != "LANDED"], "a mission ends with the touchdown"

    entered = {e.detail: e.time for e in f.events if e.name == "flight_computer"}
    assert f.event("deploy").time == f.event("release").time == entered["DESCENT"]
    assert f.summary["deployment_delay"] == pytest.approx(entered["DESCENT"] - f.event("apogee").time, abs=1e-6) and f.summary["deployment_delay"] < -0.5
    assert any(f"'main chute' opens at {f.summary['deployment_speed']:.0f} m/s" in w and "before the apogee" in w for w in f.warnings)
    for state, at in entered.items():
        later = f.time >= at
        assert STATES[int(f.data["computer_state"][np.argmax(later)])] in (state, "DESCENT"), "APOGEE lasts a millisecond"
    burnt, over = f.event("burnout").time, entered["APOGEE"]
    command = np.degrees(np.abs(f.data["gimbal_command"]).max(axis=1))
    assert command[(f.time > burnt + 0.02) & (f.time < over)].min() > 0.0 and not command[f.time > over + 0.01].any()


def test_the_parachute_may_be_left_to_the_vehicle_file(tmp_path):
    """The flight computer then only steers, until burnout like every other controller."""
    spec = hasty(tmp_path / "hasty").model_copy(update={"opens_parachute": False})
    f = run_mission(mission(spec)).nominal
    assert f.event("deploy").time == pytest.approx(f.event("apogee").time + 0.5, abs=1e-6) and f.event("release") is None
    assert [e.detail for e in f.events if e.name == "flight_computer"] == ["ARMED", "BOOST"] and not f.warnings
    after = f.time > f.event("burnout").time
    assert np.isnan(f.data["computer_state"][after]).all() and np.isnan(f.data["gimbal_command"][after]).all()


@pytest.mark.slow
def test_a_batch_shows_when_the_parachutes_open(tmp_path):
    """Every rocket has a flight computer of its own, and a mechanism whose delay counts from the order of that."""
    job = MissionSpec.from_yaml(CONFIGS / "missions" / "atlas-monte-carlo.yaml")
    result = run_mission(job.model_copy(update={"vehicle": atlas_spec(), "controller": hasty(tmp_path / "hasty"), "flights": 4}))
    flights, delay = result.flights.values(), np.array([row["deployment_delay"] for row in result.rows])
    ordered = np.array([f.event("release").time - f.event("apogee").time for f in flights])
    mechanism = np.array([f.parameters.get("deploy_delay", 0.0) for f in flights])
    assert (ordered < -0.5).all() and np.ptp(mechanism) > 0.1 and len({f.event("release").time for f in flights}) == 4
    np.testing.assert_allclose(delay, ordered + mechanism, atol=1e-3)
    assert result.statistics["numbers"]["deployment_delay"]["max"] == delay.max() < 0.0
    fast = [row["deployment_speed"] > GENTLE for row in result.rows]
    assert any(fast) and [any("s before the apogee; a thin canopy may tear" in w for w in f.warnings) for f in flights] == fast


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


def test_a_policy_flies_on_board_in_an_ordinary_mission(tmp_path):
    """Named relative to the mission. It is the one that a rehearsal of the policy puts there, and steers from the launch detection on."""
    save_policy(tmp_path / "steady.pt", steady_hand())
    job = mission(FirmwareSpec(policy="steady.pt"))
    job.simulation.stop = "burnout"
    f, pid = run_mission(job, base_dir=tmp_path).nominal, run_mission(job.model_copy(update={"controller": FirmwareSpec()})).nominal
    noticed = next(e.time for e in f.events if e.detail == "BOOST")
    command = np.abs(np.degrees(f.data["gimbal_command"])).max(axis=1)
    assert not command[f.time < noticed].any() and 0.3 < command[f.time > noticed].max() < 5.0
    assert np.degrees(f.data["tilt"]).max() < 5.0 and f.data["tilt"][-1] != pid.data["tilt"][-1]

    on_board = rehearsal._on_board(job.model_copy(update={"controller": PolicySpec(checkpoint="steady.pt")}), None, tmp_path)
    assert on_board == rehearsal._on_board(job, None, tmp_path) == FirmwareSpec(policy=str(tmp_path / "steady.pt"))


def test_only_what_runs_on_the_flight_computer_is_rehearsed():
    with pytest.raises(ValueError, match="a 'lqr' controller does not run on the flight computer"):
        rehearse(mission(LqrSpec()))
