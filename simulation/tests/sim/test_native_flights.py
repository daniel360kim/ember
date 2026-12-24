"""Whole flights in native code against the path that takes every step in Python, and what they promise about batches and threads."""

import math
import shutil
import threading
import time
from functools import partial

import numpy as np
import pytest
import torch
from flight_vehicles import F64, chute, motor, simulator, stage, vehicle

from ember_sim.control.base import Controller, Orders
from ember_sim.control.guidance_base import HoldVertical
from ember_sim.core.math3d import quat_error
from ember_sim.core.param_defs import PARAMS
from ember_sim.dynamics import compiled
from ember_sim.dynamics.compiled import CompiledPlant
from ember_sim.dynamics.interfaces import NEVER
from ember_sim.estimation.mahony import MahonyEstimator
from ember_sim.sensors.avionics import AvionicsSensors
from ember_sim.sim import native
from ember_sim.sim.adaptive import IntegrationError
from ember_sim.sim.dispersion import sample_dispersions
from ember_sim.sim.flight import FlightSimulator, FlightStopped
from ember_sim.sim.loop import ActuatorChain, ClosedLoop
from ember_sim.spec import Dispersion, DispersionSpec, EnvironmentSpec, LaunchSpec, PhysicsOptions
from ember_sim.spec.environment import Gust, Turbulence, Wind
from ember_sim.spec.vehicle import Avionics, FinSet, Gimbal, Ignition

F32 = torch.float32

pytestmark = pytest.mark.skipif(not (shutil.which("g++") or shutil.which("clang++")), reason="needs a C++ compiler")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("native")


class StepByStep:
    """A plant in native code that does not offer its functions to other native code, so Python has to take every step."""

    def __init__(self, plant, cache):
        self.fast = CompiledPlant(plant, background=False, cache_dir=cache)
        self.evaluate = self.fast.evaluate

    def __call__(self, *args):
        return self.fast(*args)


class Steering(Controller):
    """Holds the nozzle against tilt and rates. Orders the canopy when it sinks, and a second motor ``brake_at`` metres above the ground."""

    memory_size, states = 2, ("flies", "sinks")

    def __init__(self, brake_at=None):
        super().__init__()
        self.stiffness, self.brake_at = 0.3, brake_at

    def initial_memory(self, batch, *, device=None, dtype=None):
        return torch.full((batch, 2), NEVER, device=device, dtype=dtype)

    def forward(self, nav, ref, memory):
        error = quat_error(ref.quat, nav.quat)
        torque = self.stiffness * error[:, :2] - 0.05 * nav.omega[:, :2]
        sinks, low = nav.velocity[:, 2:3] < -0.5, nav.altitude < (self.brake_at or -1e3)
        now = torch.cat([sinks, sinks & low], dim=-1) & (memory >= NEVER)
        return torch.cat([-torque[:, 1:], torque[:, :1]], dim=-1), torch.where(now, nav.time + 0.0033, memory)

    def orders(self, memory):
        return Orders(recovery=memory[:, :1], ignition=memory[:, 1:] if self.brake_at else None)

    def timeline(self, memory, row=0):
        given = memory[row, 0].item()
        return [("flies", 0.0)] + ([("sinks", given)] if given < NEVER else [])


class Forgetful(Steering):
    """Does the same with a larger memory."""

    memory_size = 5

    def initial_memory(self, batch, **kind):
        return torch.nn.functional.pad(super().initial_memory(batch, **kind), (0, 3))

    def forward(self, nav, ref, memory):
        command, after = super().forward(nav, ref, memory[:, :2])
        return command, torch.cat([after, nav.omega], dim=-1)

    def orders(self, memory):
        return super().orders(memory[:, :2])


class Restless(Steering):
    """Thinks in a loop whose length depends on the state, which cannot be turned into native code."""

    def forward(self, nav, ref, memory):
        while bool((nav.omega.abs() > 1e6).any()):
            pass
        return super().forward(nav, ref, memory)


GIMBAL = Gimbal(pivot=0.05, limit_deg=8, time_constant=0.02)
FINS = FinSet(name="fins", count=4, root_chord=0.1, tip_chord=0.05, span=0.06, sweep=0.03)
WINDY = EnvironmentSpec(wind=Wind(model="power_law", speed=3.0, from_deg=200.0), turbulence=Turbulence(model="dryden", sigma=0.8),
                        gusts=[Gust(altitude=15.0, speed=2.0)])
CALM = EnvironmentSpec()


def steering(controller):
    avionics = Avionics()
    return ClosedLoop(sensors=AvionicsSensors(avionics, dt=0.01), estimator=MahonyEstimator(dt=0.01), guidance=HoldVertical(),
                      chain=ActuatorChain(GIMBAL, dt=0.01, compute_delay=0.004), controller=controller)


def finned():
    parts = [FINS, chute(delay=0.2, diameter=0.4), chute("altitude", name="main", altitude=12.0)]
    return dict(spec=vehicle(stage(motors=[motor(thrust=40.0, burn=0.6)], parts=parts)), environment=WINDY,
                launch=LaunchSpec(mode="rail", rail_length=1.0, elevation_deg=86.0, azimuth_deg=30.0, rail_friction=0.05))


def finless(controller=Steering, **kw):
    """Steered through noisy sensors, with a canopy that opens by an order."""
    return dict(spec=vehicle(stage(motors=[motor(burn=0.6, gimbal=GIMBAL)], parts=[chute()])), environment=WINDY, loop=steering(controller()), **kw)


def two_stages():
    upper = stage("upper", mass=0.3, motors=[motor(thrust=20.0, burn=0.4, name="top", ignition=Ignition(event="burnout", delay=0.4))], parts=[FINS, chute()])
    lower = stage("booster", length=0.3, nose=False, motors=[motor(thrust=50.0, burn=0.3)], parts=[FINS.model_copy(update={"name": "tail"})],
                  separation=Ignition(event="burnout", delay=0.1))
    return dict(spec=vehicle(upper, lower), environment=CALM, launch=LaunchSpec(mode="free", height=5.0, elevation_deg=80.0, velocity=(1.0, 0.0, 6.0)))


def cluster():
    """Three motors at once, then one that lights when the rocket already falls and lifts it again."""
    side = [(0.015, 0.0), (-0.015, 0.0)]
    motors = [motor(thrust=20.0, burn=0.4, name="core"), motor(thrust=10.0, burn=0.3, name="ring", positions=side),
              motor(thrust=25.0, burn=0.4, name="late", ignition=Ignition(event="time", delay=1.6))]
    return dict(spec=vehicle(stage(motors=motors, parts=[FINS, chute("time", time=3.0)])), environment=CALM)


def braking():
    """A second motor waits for the order of the flight computer."""
    motors = [motor(burn=0.5, gimbal=GIMBAL), motor(thrust=20.0, burn=0.3, name="brake", ignition=Ignition(event="command"))]
    return dict(spec=vehicle(stage(motors=motors, parts=[chute(diameter=0.3)])), environment=CALM, loop=steering(Steering(brake_at=4.0)))


OPTIONS = dict(physics=PhysicsOptions(), rtol=1e-5, atol=1e-6, dt_max=0.1, output_rate=50)


def pair(cache, spec, **kw):
    """The same simulator with native code for whole flights, and with every step in Python."""
    return tuple(simulator(spec, rhs=rhs, **{**OPTIONS, **kw}) for rhs in both_ways(cache))


def both_ways(cache):
    return partial(CompiledPlant, background=False, cache_dir=cache), partial(StepByStep, cache=cache)


def scattered(rows, dtype=F64):
    """Every parameter varied over its usual spread."""
    usual = DispersionSpec(parameters={p.name: Dispersion(low=p.spread[0], high=p.spread[1]) for p in PARAMS})
    return sample_dispersions(usual, rows, 5, dtype=dtype)


def assert_native(sim, ticks=True):
    """Nothing in it was left to Python, but for the control ticks if they cannot be helped."""
    for body in sim.bodies:
        if body.legs.functions is not None:
            assert body.legs.functions.failure is None and body.charted.failure is None and body.legs._plans
            assert body.legs.ticks is None or (body.legs.ticks.failure is None) == ticks


def assert_agree(ours, theirs, instants, share):
    """Events to ``instants`` seconds, channels to a share of their largest value or of 1."""
    for a, b in zip(ours, theirs, strict=True):
        assert [(e.name, e.detail) for e in a.events] == [(e.name, e.detail) for e in b.events] and a.warnings == b.warnings
        np.testing.assert_allclose([e.time for e in a.events], [e.time for e in b.events], atol=instants)
        assert a.data.keys() == b.data.keys() and len(a.time) == len(b.time)
        np.testing.assert_allclose(a.time, b.time, atol=instants)
        for name, values in b.data.items():
            np.testing.assert_allclose(a.data[name], values, rtol=0, atol=share * max(1.0, np.nanmax(np.abs(values), initial=0.0)), err_msg=name)


@pytest.mark.slow
@pytest.mark.parametrize("case, happens", [(finned, ("rail_exit", "deploy")), (finless, ("release", "landing")), (two_stages, ("separation", "landing")),
                                           (cluster, ("ignition", "landing")), (braking, ("ignition", "release"))])
@pytest.mark.parametrize("rows", [1, 11])
def test_flights_agree_with_those_step_by_step(cache, case, happens, rows):
    fast, slow = pair(cache, **case())
    ours, theirs = (sim.fly(scattered(rows), seed=3) for sim in (fast, slow))
    assert_native(fast)
    assert all(ours[0].event(name) is not None for name in happens)
    assert_agree(ours, theirs, 1e-6, 1e-5)
    assert max(len(f.events) for f in ours) >= 6


@pytest.mark.slow
def test_fixed_steps(cache):
    fast, slow = pair(cache, **finned(), integrator="rk4", dt=0.01)
    assert_agree(*(sim.fly(scattered(3)) for sim in (fast, slow)), 1e-6, 1e-5)
    assert_native(fast)


@pytest.mark.slow
def test_single_precision(cache):
    """The two ways differ by rounding errors, which are larger here and which the turbulence passes on to the end of the flight."""
    double, _ = pair(cache, **finned())
    double.vehicle.to(dtype=F32)
    settings = double.settings.model_copy(update={"rtol": 1e-4, "atol": 1e-5})
    fast, slow = (FlightSimulator(double.vehicle, settings, double.launch, rhs=rhs) for rhs in both_ways(cache))
    assert_agree(*(sim.fly(scattered(3, F32)) for sim in (fast, slow)), 2e-3, 2e-2)
    assert_native(fast)


# --- one flight among others -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def steered(cache):
    """A simulator in native code, and eleven dispersed flights of it with the numbers 5 to 15."""
    fast, _ = pair(cache, **finless())
    return fast, scattered(11), fast.fly(scattered(11), seed=3, numbers=range(5, 16))


def assert_same_flight(a, b):
    """To the last bit."""
    np.testing.assert_array_equal(a.time, b.time)
    assert a.events == b.events and a.warnings == b.warnings and a.parameters == b.parameters and a.data.keys() == b.data.keys()
    for name in a.data:
        np.testing.assert_array_equal(a.data[name], b.data[name], err_msg=name)


def test_a_flight_is_the_same_whoever_flies_next_to_it(steered):
    fast, ep, together = steered
    for k in (0, 7):
        assert_same_flight(fast.fly(ep.index([k]), seed=3, numbers=[5 + k])[0], together[k])
    order = [8, 2, 10, 0, 5]
    for k, flight in zip(order, fast.fly(ep.index(order), seed=3, numbers=[5 + k for k in order])):
        assert_same_flight(flight, together[k])


@pytest.mark.parametrize("threads, patience", [(1, 0.25), (3, 0.25), (3, 0.0)])
def test_neither_threads_nor_pauses_change_a_flight(steered, monkeypatch, threads, patience):
    fast, ep, before = steered
    monkeypatch.setattr(native, "_PATIENCE", patience)
    monkeypatch.setattr("ember_sim.sim.flight._INSTANTS", 1000)         # or all flights would be charted in one thread
    with compiled.native_threads_only(threads):
        for a, b in zip(fast.fly(ep, seed=3, numbers=range(5, 16)), before):
            assert_same_flight(a, b)


def test_a_rocket_that_cannot_be_integrated_does_not_stop_the_others(steered):
    fast, ep, together = steered
    broken = ep.replace(thrust_scale=torch.where(torch.arange(11)[:, None] == 4, math.nan, ep.thrust_scale))
    flights = fast.fly(broken, seed=3, numbers=range(5, 16))
    assert flights[4].events[-1].name == "failed" and "the integration failed" in flights[4].warnings[-1]
    for k in (0, 3, 5, 10):
        assert_same_flight(flights[k], together[k])
    with pytest.raises(IntegrationError, match="not finite"):
        fast.fly(broken.index([4]))


# --- what Python still does ----------------------------------------------------------------------------------------


def test_new_gains_are_used_at_once(steered):
    fast, ep, together = steered
    controller, one = fast.loop.controller, ep.index([0])
    controller.stiffness = 0.6
    stiffer = fast.fly(one, seed=3, numbers=[5])[0]
    controller.stiffness = 0.3
    assert np.abs(stiffer.data["gimbal_command"][:20] - together[0].data["gimbal_command"][:20]).max() > 1e-4
    assert_same_flight(fast.fly(one, seed=3, numbers=[5])[0], together[0])


def test_a_controller_that_becomes_another_one(steered, cache, monkeypatch):
    """Its ticks stay in Python until there is code for them again."""
    _, ep, together = steered
    fast = simulator(rhs=partial(CompiledPlant, cache_dir=cache), **OPTIONS, **finless())
    compile_, go = compiled._compile, threading.Event()
    monkeypatch.setattr(compiled, "_compile", lambda *args: (go.wait(30), compile_(*args)))
    once = lambda: fast.fly(ep.index([0]), seed=3, numbers=[5])  # noqa: E731
    try:
        assert_same_flight(once()[0], together[0])
        fast.loop.controller.remark = "words are part of the structure"
        flight, ticks = once(), fast.bodies[0].legs.ticks
        assert ticks["tick"] is None
        assert_agree(flight, together[:1], 1e-6, 1e-5)
    finally:
        go.set()
    assert ticks.wait()
    assert_same_flight(once()[0], together[0])
    fast.loop.controller = Forgetful()
    assert_agree(once(), together[:1], 1e-6, 1e-5)


def test_new_settings_are_used_at_once(steered, cache):
    """Calibration and design studies change them between the flights of one simulator."""
    fast, ep, together = steered
    usual, one = fast.settings, ep.index([0])
    try:
        for change in (dict(output_rate=20.0), dict(integrator="rk4", dt=0.01), dict(ground_height=1.0)):
            fast.settings = usual.model_copy(update={"stop": "landing", **change})
            fresh = FlightSimulator(fast.vehicle, fast.settings, fast.launch, fast.loop, rhs=partial(CompiledPlant, background=False, cache_dir=cache))
            changed = fast.fly(one, seed=3, numbers=[5])[0]
            assert_same_flight(changed, fresh.fly(one, seed=3, numbers=[5])[0])
            assert not np.array_equal(changed.time, together[0].time)
    finally:
        fast.settings = usual
    assert_same_flight(fast.fly(one, seed=3, numbers=[5])[0], together[0])


@pytest.mark.slow
def test_a_controller_that_only_python_can_run(cache):
    """Its ticks alternate with native code, which takes the steps between them."""
    fast, slow = pair(cache, **finless(Restless))
    ours, theirs = (sim.fly(scattered(4), seed=3) for sim in (fast, slow))
    assert_native(fast, ticks=False)
    assert "branch on the state" in str(fast.bodies[0].legs.ticks.failure)
    assert_agree(ours, theirs, 1e-6, 1e-5)


@pytest.mark.slow
def test_the_first_flights_of_a_new_vehicle(steered, tmp_path):
    """They start at once, in Python. The compiler works on the plant alone, then on the rest, and at some time flights are native."""
    _, ep, together = steered
    fast, one = simulator(rhs=partial(CompiledPlant, cache_dir=tmp_path), **OPTIONS, **finless()), ep.index([0])
    body, kinds = fast.bodies[0], lambda: {path.name.split("-")[0] for path in tmp_path.iterdir()}
    until = time.monotonic() + 100.0
    while not body.legs._plans:
        assert time.monotonic() < until
        if body.legs.functions is None:
            assert kinds() <= {"plant"}
        assert_agree(fast.fly(one, seed=3, numbers=[5]), together[:1], 1e-6, 1e-5)
    assert body.legs.ticks.wait() and body.charted.wait()
    assert_same_flight(fast.fly(one, seed=3, numbers=[5])[0], together[0])


def test_native_code_takes_over_in_the_middle_of_a_flight(steered, monkeypatch):
    """As it does in the first flight of a new vehicle, when the compiler has finished."""
    fast, ep, together = steered
    plan, waiting = native.NativeLegs.plan, iter(range(60))
    monkeypatch.setattr(native.NativeLegs, "plan", lambda self, *args: plan(self, *args) if next(waiting, None) is None else None)
    assert_agree(fast.fly(ep, seed=3, numbers=range(5, 16)), together, 1e-6, 1e-5)
    assert next(waiting, None) is None


def test_progress_and_stopping(steered, monkeypatch):
    fast, ep, _ = steered
    seen = []
    monkeypatch.setattr("ember_sim.sim.flight._LOOK_EVERY", 0.0)
    fast.fly(ep, progress=lambda fraction, text: seen.append(fraction))
    assert len(seen) > 5 and seen == sorted(seen) and 0.0 <= seen[0] and seen[-1] <= 1.0
    with pytest.raises(FlightStopped):
        fast.fly(ep, should_stop=lambda: True)


@pytest.mark.filterwarnings("ignore:the plant runs without native code")
def test_without_a_compiler_every_step_is_taken_in_python(steered, tmp_path, monkeypatch):
    monkeypatch.setattr(compiled.shutil, "which", lambda name: None)
    slow, _ = pair(tmp_path, **finless(), t_max=0.3, stop="time")
    _, ep, together = steered
    flight, n = slow.fly(ep.index([0]), seed=3, numbers=[5])[0], 15
    for name in ("position", "gimbal_command", "nav_attitude_error"):
        np.testing.assert_allclose(flight.data[name][:n], together[0].data[name][:n], atol=1e-9)


def test_a_driver_that_cannot_be_built_is_no_secret(steered, cache, tmp_path, monkeypatch):
    """For example because the compiler knows no threads. The physics are native all the same, and Python goes from step to step."""
    def compile_(source, library):
        raise compiled._Unsupported(f"no {library.name.split('-')[0]} here")

    monkeypatch.setattr(compiled, "_compile", compile_)
    folder = shutil.copytree(cache, tmp_path / "native", ignore=shutil.ignore_patterns("driver-*"))
    fast, ep, together = steered
    lame = FlightSimulator(fast.vehicle, fast.settings, fast.launch, fast.loop, rhs=partial(CompiledPlant, background=False, cache_dir=folder))
    with pytest.warns(RuntimeWarning, match="from step to step in Python.*no driver here") as said:
        flights = lame.fly(ep.index([0, 1]), seed=3, numbers=[5, 6])
    assert len(said) == 1
    assert_agree(flights, together[:2], 1e-6, 1e-5)
