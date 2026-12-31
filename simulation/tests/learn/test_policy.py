"""Networks, what goes into them and comes out, and flying them outside the environment."""

import math
import shutil
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
import yaml
from scipy.optimize import brentq
from small_runs import F64, TILT_AND_RATE, atlas, lively_actor, make_env, steady_pilot, training

from ember_sim.control.base import Controller, NavState, Reference
from ember_sim.core.integrate import rk4_step
from ember_sim.core.math3d import matvec, quat_exp, quat_mul, quat_to_matrix
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.dynamics import compiled
from ember_sim.dynamics.interfaces import NEVER
from ember_sim.io.v1_yaml import load_v1
from ember_sim.learn.observations import FEATURES, INTEGRAL_LIMIT, MOUNT_FEATURES, Observer
from ember_sim.learn.policy import ActorNet, IgnitionRule, LandingBurn, MountFacts, MountMotion, PolicyController, PolicyInterface, build_interface, load_policy, save_policy, vehicle_facts
from ember_sim.runs import RunStore
from ember_sim.sim.assemble import build_loop
from ember_sim.sim.flight import FlightSimulator
from ember_sim.sim.mission import run_mission
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import (
    AscentTask, Dispersion, DispersionSpec, EstimatorSpec, GuidanceSpec, LandingTask, LaunchSpec, LqrSpec, MissionSpec, PidSpec, PolicyNetSpec, PolicySpec,
    SimulationSpec,
)

DT = 0.01
EVERYTHING = [name for name in FEATURES if name not in MOUNT_FEATURES]


def navigation(batch=1, *, time=1.0, turn=(0.0, 0.0, 0.0), **kw):
    like = torch.zeros(batch, 3, dtype=F64)
    fill = lambda v: torch.as_tensor(v, dtype=F64).expand(batch, -1)  # noqa: E731
    given = {name: fill(kw[name]) if name in kw else like for name in ("omega", "accel", "velocity", "position")}
    return NavState(like[:, :1] + time, quat_exp(fill(turn)), altitude=fill(kw.get("altitude", [0.0])), **given)


def upright(batch=1, rate=(0.0, 0.0, 0.0)):
    return Reference(torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=F64).expand(batch, -1), torch.tensor([rate], dtype=F64).expand(batch, -1))


# --- network -------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["mlp", "gru", "linear"])
def test_untrained_networks_hardly_move_the_nozzle(kind):
    torch.manual_seed(0)
    actor = ActorNet(PolicyNetSpec(type=kind, hidden=[24, 16]), 7, 3)
    memory = actor.initial_memory(5)
    assert memory.shape == (5, 16 if kind == "gru" else 0)
    action, after = actor(3.0 * torch.randn(5, 7), memory)
    assert action.shape == (5, 3) and 0 < action.abs().max() < 0.05
    assert after.shape == memory.shape and (kind != "gru" or after.any())
    torch.testing.assert_close(torch.tanh(actor.latent(torch.ones(1, 7), memory[:1])[0]), actor(torch.ones(1, 7), memory[:1])[0])


# --- observations ----------------------------------------------------------------------------------


def test_features_have_the_documented_scales_and_order():
    observer = Observer(list(FEATURES), actions=2, dt=DT).double()
    nav = navigation(time=2.0, turn=(math.radians(-5.0), 0.0, 0.0), omega=[0.1, 0.2, 0.3], accel=[1.0, 2.0, 20.0], altitude=[25.0], velocity=[3.0, 4.0, 10.0],
                     position=[1.0, 2.0, 25.0])
    memory = observer.remember(torch.tensor([[0.5, -0.5]], dtype=F64), torch.zeros(1, observer.memory_size, dtype=F64))
    mount = torch.tensor([[math.radians(90.0), math.radians(45.0)]], dtype=F64)      # tilts toward body y, which turns the rocket about x
    obs, _ = observer(nav, upright(rate=(0.4, 0.5, 0.6)), torch.tensor([[0.25]], dtype=F64), memory, mount)
    seen = dict(zip(observer.labels, obs[0].tolist()))
    half = 2 * math.sin(math.radians(2.5))
    expected = {
        "attitude_error.x": half / math.radians(10), "attitude_error.y": 0.0, "body_rate.x": 0.1, "body_rate.z": 0.3, "attitude_integral.x": DT * half / 0.1,
        "previous_action.0": 0.5, "previous_action.1": -0.5, "time": 0.2, "burn_fraction": 0.25, "altitude": 0.5, "vertical_speed": 0.5,
        "velocity.x": 0.3, "velocity.y": 0.4, "velocity.up": 1.0, "position.x": 0.1, "position.up": 2.5, "specific_force.z": 1.0, "reference_rate.y": 0.5,
        "mount_rotation": 0.5, "mount_attitude_error.in": -half / math.radians(10), "mount_attitude_error.across": 0.0, "mount_body_rate.in": -0.1, "mount_body_rate.across": 0.2,
        "mount_attitude_integral.in": -DT * half / 0.1,
    }
    assert {k: seen[k] for k in expected} == pytest.approx(expected, abs=1e-9)
    assert len(seen) == observer.size == sum(len(f.parts) or 2 for f in FEATURES.values())


def test_horizontal_motion_is_seen_from_the_rocket():
    """Whatever the heading, a drift toward the side of body +x reads as +x, and tilt changes nothing."""
    observer = Observer(["velocity", "position"], actions=2, dt=DT).double()
    heading, tilt = 2.0, torch.tensor([[0.2, -0.1, 0.0]], dtype=F64)
    toward_x = [math.cos(heading), math.sin(heading), 0.0]
    nav = navigation(velocity=[*toward_x[:2], -7.0], position=[3 * v for v in toward_x])
    nav.quat = quat_mul(quat_exp(tilt), quat_exp(torch.tensor([[0.0, 0.0, heading]], dtype=F64)))
    obs, _ = observer(nav, upright(), torch.zeros(1, 1, dtype=F64), torch.zeros(1, observer.memory_size, dtype=F64))
    np.testing.assert_allclose(obs[0], [0.1, 0.0, -0.7, 0.3, 0.0, 0.0], atol=1e-9)


def test_history_and_integral():
    observer = Observer(["body_rate", "attitude_integral"], actions=2, dt=DT, history=3).double()
    memory = torch.zeros(1, observer.memory_size, dtype=F64)
    for k in range(1, 5):
        obs, memory = observer(navigation(turn=(0.0, -0.3, 0.0), omega=[k, 0.0, 0.0]), upright(), torch.zeros(1, 1, dtype=F64), memory)
    assert observer.size == 15 and observer.labels[5] == "body_rate.x@-1"
    np.testing.assert_allclose(obs[0, [0, 5, 10]], [4.0, 3.0, 2.0])
    np.testing.assert_allclose(obs[0, [4, 9]], np.array([4, 3]) * DT * 2 * math.sin(0.15) / 0.1)
    for _ in range(300):
        obs, memory = observer(navigation(turn=(0.0, -0.3, 0.0)), upright(), torch.zeros(1, 1, dtype=F64), memory)
    assert float(obs[0, 4]) == pytest.approx(INTEGRAL_LIMIT / 0.1)


# --- actions ----------------------------------------------------------------------------------------


def interface_for(**policy):
    facts = vehicle_facts(atlas(), dt=DT)
    return build_interface(PolicyNetSpec(**policy), facts, atlas()).double()


@pytest.mark.parametrize("axis", [0, 1])
def test_torque_action_makes_that_torque(axis):
    """v1's action: what the nozzle does to the plant is the body torque asked for."""
    interface, plant = interface_for(action="torque"), atlas().plant
    action = torch.zeros(1, 2, dtype=F64)
    action[0, axis] = 0.6
    command, _ = interface.command(action, navigation(time=1.5), upright(), interface.initial_memory(1, dtype=F64))
    x = plant.layout.zeros(1, dtype=F64)
    x[:, S.GIMBAL] = command
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    moment = plant.evaluate(torch.full((1, 1), 1.5, dtype=F64), x, command, ctx).thrust.moment_b[0]
    assert float(moment[axis]) == pytest.approx(0.6 * interface.facts.full_torque, rel=0.01)
    assert abs(float(moment[1 - axis])) < 1e-9


def test_rate_action_accumulates_up_to_the_limit():
    interface = interface_for(action="gimbal_rate")
    memory, angles = interface.initial_memory(1, dtype=F64), []
    for _ in range(10):
        command, memory = interface.command(torch.tensor([[1.0, -0.1]], dtype=F64), navigation(), upright(), memory)
        angles.append(command[0].tolist())
    np.testing.assert_allclose(np.degrees(angles[:3]), [[1.0, -0.1], [2.0, -0.2], [3.0, -0.3]], atol=1e-9)    # 100 deg/s for 10 ms
    assert np.degrees(angles[-1][0]) == pytest.approx(5.0)


@pytest.mark.parametrize("action", ["gimbal", "gimbal_rate", "torque", "residual"])
def test_labels_invert_the_action(action):
    interface = interface_for(action=action, residual_base=PidSpec(), observations=["previous_action", "attitude_integral"])
    nav, ref = navigation(turn=(0.02, -0.01, 0.0), time=2.0), upright()
    _, memory = interface.command(torch.tensor([[0.3, -0.2]], dtype=F64), nav, ref, interface.initial_memory(1, dtype=F64))
    wanted = torch.tensor([[0.4, 0.7]], dtype=F64)
    command, _ = interface.command(wanted, nav, ref, memory)
    torch.testing.assert_close(interface.label(command, nav, ref, memory), wanted)


def test_residual_policy_corrects_its_base_controller():
    interface = interface_for(action="residual", residual_base=PidSpec(kp=0.5, ki=0.0, kd=0.0), residual_scale=0.2)
    nav, memory = navigation(turn=(0.04, 0.0, 0.0)), interface.initial_memory(1, dtype=F64)
    alone, _ = interface.command(torch.zeros(1, 2, dtype=F64), nav, upright(), memory)
    corrected, _ = interface.command(torch.tensor([[1.0, 0.0]], dtype=F64), nav, upright(), memory)
    np.testing.assert_allclose(alone[0], [0.0, -0.5 * math.sin(0.04)], atol=1e-9)
    np.testing.assert_allclose((corrected - alone)[0], [0.2 * math.radians(5.0), 0.0], atol=1e-12)
    with pytest.raises(ValueError, match="residual_base"):
        interface_for(action="residual")


class CountsDown(Controller):
    memory_size = 1

    def initial_memory(self, batch, *, device=None, dtype=None):
        return torch.full((batch, 1), 3.0, device=device, dtype=dtype)

    def forward(self, nav, ref, memory):
        return 0.01 * memory.expand(-1, 2), memory - 1.0


def test_base_controller_starts_from_its_own_memory():
    interface = PolicyInterface(PolicyNetSpec(action="residual"), vehicle_facts(atlas(), dt=DT), CountsDown())
    memory, out = interface.initial_memory(1, dtype=F64), []
    for _ in range(3):
        command, memory = interface.command(torch.zeros(1, 2, dtype=F64), navigation(), upright(), memory)
        out.append(float(command[0, 0]))
    assert out == pytest.approx([0.03, 0.02, 0.01])


def test_landing_motor_lights_at_the_instant_the_height_is_right():
    """Free fall in ticks of 10 ms, against the crossing computed for the continuous fall."""
    speeds = np.linspace(0.0, 30.0, 61)
    rule = IgnitionRule(LandingBurn(tuple(speeds), tuple(speeds**2 / 20.0), centre=0.4, authority=0.25), DT).double()
    for shift in (None, 0.5):
        factor = 1.0 if shift is None else 1.125
        fall = lambda t: (30.0 - 6.0 * t - 0.5 * 9.81 * t * t, 6.0 + 9.81 * t)  # noqa: E731
        exact = brentq(lambda t: fall(t)[0] - factor * fall(t)[1] ** 2 / 20.0, 0.0, 2.0)
        lit = torch.full((1, 1), NEVER, dtype=F64)
        for k in range(200):
            height, speed = fall(k * DT)
            nav = navigation(time=k * DT, altitude=[height + 0.4], velocity=[0.0, 0.0, -speed])
            lit = rule(nav, None if shift is None else torch.full((1, 1), shift, dtype=F64), lit)
        assert float(lit) == pytest.approx(exact, abs=1e-4)


# --- flying a policy ------------------------------------------------------------------------------------


@pytest.mark.parametrize("task, estimator, policy", [
    (AscentTask(start="pad"), "truth", PolicyNetSpec(type="gru", hidden=[12, 8], history=2, action="gimbal_rate", observations=EVERYTHING)),
    (AscentTask(start="pad"), "mahony", PolicyNetSpec(hidden=[8], action="torque", observations=["attitude_error", "body_rate", "attitude_integral", "previous_action"])),
    (LandingTask(altitude=(12, 13), descent_speed=(13, 14), ignition_authority=0.2), "truth", PolicyNetSpec(type="linear", observations=EVERYTHING)),
], ids=["ascent-gru", "ascent-mahony", "landing-linear"])
def test_policy_controller_repeats_the_environment_bit_by_bit(task, estimator, policy):
    env = make_env(training(task, envs=3, estimator=estimator, policy=policy), dtype=F64)
    env._generator = None                       # no sensor noise, which neither side could repeat
    draw = torch.Generator().manual_seed(1)
    env.state = env._episodes(3, draw, 1.0)
    s, plant, actor = env.state, env.plant, lively_actor(env)
    controller = env.controller(actor)
    loop = build_loop(atlas(task.type), estimator=env.spec.estimator, guidance=env.task.guidance, controller=controller)
    t, x, ctx, memory = s.t, s.x, s.ctx, s.loop
    memory.controller = controller.initial_memory(3, dtype=F64)
    hidden, obs, nav, ref = actor.initial_memory(3, dtype=F64), s.obs, s.nav, s.ref
    with torch.no_grad():
        for k in range(24):
            action, hidden = actor(obs, hidden)
            obs = env._advance(env.state, action, None)
            env.state, obs = obs[0], obs[0].obs

            command, memory.controller = loop.controller(nav, ref, memory.controller)
            if env.task.lights_motor:
                ctx = ctx.replace(t_ignite=controller.interface.lit_at(memory.controller))
            u, memory = loop.actuate(command, ctx.ep, memory)
            assert torch.equal(command, env.state.loop.command), f"command of tick {k}"
            x = rk4_step(lambda time, state: plant(time, state, u, ctx), t, x, env.dt)  # noqa: B023
            t = t + env.dt
            lifted = x[:, 9:10] > 1e-5
            ctx = ctx.replace(on_rail=ctx.on_rail * ~lifted)
            nav, ref, memory = loop.observe(t, plant.evaluate(t, x, u, ctx), x, ctx, memory)
    assert torch.equal(x, env.state.x) and env.state.loop.command.abs().max() > 1e-3
    assert not env.task.lights_motor or (ctx.t_ignite < NEVER).any(), "the motor should have been lit"


def test_a_landing_policy_flies_a_mission_as_in_training(tmp_path, monkeypatch):
    """It falls, lights the motor by itself between two ticks and touches down. The environment steps 5 ms at a time, across
    the ignition as well, which costs it some millimetres; the simulator steps on the ignition and finds the touchdown."""
    monkeypatch.setattr(compiled, "CompiledPlant", lambda plant: plant)
    varied = {"thrust_scale": 1.01, "dry_mass_scale": 1.005, "gimbal_bias": [0.004, -0.003], "wind_offset": [1.0, -0.5, 0.0], "ignition_delay": 0.004}
    fixed = DispersionSpec(parameters={name: Dispersion(distribution="fixed", low=value) for name, value in varied.items()})
    task = LandingTask(altitude=(8.0, 9.0), descent_speed=(9.0, 10.0), initial_tilt_deg=0.0, lateral_offset=0.0, ignition_authority=0.2)
    env = make_env(training(task, envs=1, policy=PolicyNetSpec(type="linear", observations=TILT_AND_RATE), sim_dt=0.005, randomization=fixed), dtype=F64)
    env.autoreset, actor = False, steady_pilot(env, shift=-0.05)
    save_policy(tmp_path / "lander.pt", env.controller(actor))
    env.reset(torch.Generator().manual_seed(3))
    states = [env.state]
    with torch.no_grad():
        while not (len(states) > 1 and step.terminated):
            step = env.step(actor(env.state.obs, torch.zeros(1, 0, dtype=F64))[0])
            states.append(env.state)
    lit, first = float(env.interface.lit_at(env.state.policy)) + 0.004, states[0].x[0]
    assert step.success and lit > 0.1 and abs(lit / DT - round(lit / DT)) > 0.05, "a soft landing on a motor that is lit between two ticks"

    vehicle = env.spec.vehicle.model_copy(deep=True)
    vehicle.stages[0].motors[0].ignition.event = "command"
    next(p for p in vehicle.stages[0].parts if p.type == "parachute").trigger.event = "never"
    launch = LaunchSpec(mode="free", height=float(first[2] - states[0].cg[0, 2]), velocity=tuple(first[S.VEL].tolist()), roll_deg=math.degrees(2 * math.atan2(first[5], first[6])))
    result = run_mission(MissionSpec(vehicle=vehicle, environment=env.spec.environment, launch=launch, controller=PolicySpec(checkpoint=str(tmp_path / "lander.pt")),
                                     simulation=SimulationSpec(output_rate=100.0), dispersions=fixed))
    flight, down = result.nominal, result.nominal.event("landing")
    assert flight.event("ignition").time == pytest.approx(lit, abs=1e-5) and result.rows[0]["outcome"] == "landed" and flight.warnings == []
    assert float(states[-2].t) < down.time <= float(states[-1].t), "in the tick in which the environment is down"
    theirs, at = torch.cat([s.x for s in states[:-1]]).numpy(), np.searchsorted(flight.time, DT * np.arange(len(states) - 1) - 1e-9)
    for channel, part, apart in (("position", S.POS, 5e-3), ("velocity", S.VEL, 5e-3), ("quaternion", S.QUAT, 1e-4), ("omega", S.OMEGA, 1e-3)):
        np.testing.assert_allclose(flight.data[channel][at], theirs[:, part], atol=apart, err_msg=channel)
    speeds = [float(-s.x[0, 9]) for s in states[-2:]]
    assert min(speeds) - 0.005 < -flight.data["vertical_speed"][-1] < max(speeds) + 0.005 and max(speeds) < 2.0


@pytest.mark.slow
@pytest.mark.skipif(not (shutil.which("g++") or shutil.which("clang++")), reason="needs a C++ compiler")
@pytest.mark.parametrize("task, policy", [
    (AscentTask(), PolicyNetSpec(type="gru", hidden=[16, 8], history=2)),
    (LandingTask(altitude=(8.0, 9.0), descent_speed=(9.0, 10.0), ignition_authority=0.2), PolicyNetSpec(type="linear", observations=TILT_AND_RATE)),
], ids=["ascent", "landing"])
def test_a_network_steers_in_native_code(task, policy, tmp_path):
    """Its flights are those in which torch works out every tick, with the ignition that it orders, but take a tenth of the time."""
    env = make_env(training(task, policy=policy), dtype=F64)
    spec, launch = env.spec.vehicle.model_copy(deep=True), LaunchSpec(mode="pad")
    if task.type == "landing":
        spec.stages[0].motors[0].ignition.event = "command"
        next(p for p in spec.stages[0].parts if p.type == "parachute").trigger.event = "never"
        launch = LaunchSpec(mode="free", height=8.0, velocity=(0.0, 0.0, -9.5))
    vehicle, native = compile_vehicle(spec, launch=launch), partial(compiled.CompiledPlant, background=False, cache_dir=tmp_path)
    controller = env.controller(steady_pilot(env) if policy.type == "linear" else lively_actor(env))
    loop = build_loop(vehicle, estimator=EstimatorSpec(type="mahony"), guidance=GuidanceSpec(), controller=controller, dt=DT)
    settings = SimulationSpec(stop="landing" if task.type == "landing" else "burnout")
    fast, slow = (FlightSimulator(vehicle, settings, launch, loop, rhs=rhs) for rhs in (native, lambda plant: native(plant).__call__))
    ep = EpisodeParams.nominal(3, dtype=F64).replace(thrust_scale=torch.tensor([[1.0], [1.02], [0.97]]),
                                                     gimbal_bias=torch.tensor([[0.0, 0.0], [0.004, 0.0], [0.0, -0.003]]))
    for a, b in zip(fast.fly(ep, seed=2), slow.fly(ep, seed=2)):
        assert [e.name for e in a.events] == [e.name for e in b.events] and "ignition" in [e.name for e in a.events]
        np.testing.assert_allclose([e.time for e in a.events], [e.time for e in b.events], atol=1e-6)
        np.testing.assert_allclose(a.data["position"], b.data["position"], atol=1e-5)
        np.testing.assert_allclose(a.data["gimbal_command"], b.data["gimbal_command"], atol=1e-5)
        assert np.nanmax(np.abs(a.data["gimbal_command"])) > 1e-3
    assert fast.bodies[0].legs.ticks.failure is None


# --- files -------------------------------------------------------------------------------------------------


def commands(controller, steps=4):
    controller, memory, out = controller.double(), controller.initial_memory(2, dtype=F64), []
    generator = torch.Generator().manual_seed(0)
    for k in range(steps):
        nav = navigation(2, time=0.5 + k * DT, turn=(0.1 * torch.randn(3, generator=generator, dtype=F64)).tolist(), omega=[0.1 * k, -0.2, 0.0], altitude=[5.0])
        command, memory = controller(nav, upright(2), memory)
        out.append(command)
    return torch.stack(out)


@pytest.mark.parametrize("policy", [
    PolicyNetSpec(type="gru", hidden=[8, 6], history=3, observations=["attitude_error", "body_rate", "burn_fraction", "previous_action"]),
    PolicyNetSpec(hidden=[8], activation="elu", action="residual", residual_base=LqrSpec(knots=8), residual_scale=0.5),
], ids=["gru", "residual"])
def test_checkpoint_flies_like_the_original(policy, tmp_path):
    env = make_env(training(policy=policy))
    controller = env.controller(lively_actor(env))
    save_policy(tmp_path / "p.pt", controller, iteration=7, optimiser={"step": torch.tensor(3)})
    needs_vehicle = policy.action == "residual"
    if needs_vehicle:
        with pytest.raises(ValueError, match="pass the vehicle"):
            load_policy(tmp_path / "p.pt")
    loaded = load_policy(tmp_path / "p.pt", atlas() if needs_vehicle else None)
    torch.testing.assert_close(commands(loaded), commands(controller), rtol=1e-6, atol=1e-9)
    assert loaded.interface.facts == controller.interface.facts and loaded.interface.facts.vehicle == "Atlas"
    assert loaded.dt == env.dt and torch.load(tmp_path / "p.pt")["extra"]["iteration"] == 7


def test_checkpoint_keeps_the_scales_it_was_trained_with(tmp_path, monkeypatch):
    env = make_env(training())
    controller = env.controller(lively_actor(env))
    save_policy(tmp_path / "p.pt", controller)
    monkeypatch.setitem(FEATURES, "body_rate", replace(FEATURES["body_rate"], scale=7.0))
    torch.testing.assert_close(commands(load_policy(tmp_path / "p.pt")), commands(controller), rtol=1e-6, atol=1e-9)
    monkeypatch.setitem(FEATURES, "body_rate", replace(FEATURES["body_rate"], parts=("x", "y")))
    with pytest.raises(ValueError, match="was trained on attitude_error.x, .*body_rate.z, but"):
        load_policy(tmp_path / "p.pt")


def test_policies_are_found_by_run_id(tmp_path):
    env, store = make_env(training()), RunStore(tmp_path)
    run = store.create("train", "test", env.spec)
    with pytest.raises(FileNotFoundError, match="has not saved"):
        load_policy(run.id, store=store)
    fly = lambda: commands(load_policy(run.id, store=store))  # noqa: E731
    good, bad = (env.controller(lively_actor(env, seed)) for seed in (1, 2))
    save_policy(run.file("checkpoints", "last.pt"), bad)
    torch.testing.assert_close(fly(), commands(bad), rtol=1e-6, atol=1e-9)
    save_policy(run.file("checkpoints", "best.pt"), good)
    save_policy(run.file("checkpoints", "last.pt"), bad)
    torch.testing.assert_close(fly(), commands(good), rtol=1e-6, atol=1e-9)
    with pytest.raises(FileNotFoundError, match="neither a checkpoint file nor a run"):
        load_policy("20200101-000000-nothing-0000", store=store)
    torch.save({"weights": torch.zeros(3)}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="not a policy checkpoint"):
        load_policy(tmp_path / "other.pt")


def test_mismatched_network_is_refused():
    env = make_env(training())
    with pytest.raises(ValueError, match="takes 4 numbers"):
        PolicyController(ActorNet(env.spec.policy, 4, 2), env.interface)


# --- v1 -------------------------------------------------------------------------------------------------------


def test_v1_checkpoint_flies_as_it_did(root, tmp_path, monkeypatch):
    """The prototype's network and its conversion from torque to nozzle angle, on the prototype's rocket."""
    legacy = root / "legacy"
    if not legacy.is_dir():
        pytest.skip("the v1 prototype is not in this checkout")
    monkeypatch.syspath_prepend(legacy / "src")
    from policy.mlp import MLP
    from vehicle.atlas_v1 import build_vehicle
    from vehicle.config import VehicleConfig

    torch.manual_seed(4)
    v1 = MLP(5, 2, 32, 0.4)
    (tmp_path / "checkpoints").mkdir()
    torch.save({"epoch": 3, "policy_state_dict": v1.state_dict(), "optimizer_state_dict": {"state": {}, "param_groups": []}, "loss": 0.1}, tmp_path / "checkpoints" / "best.pt")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"policy": {"type": "MLP", "max_output": 0.4}}))
    config = legacy / "configs" / "vehicles" / "atlas.yaml"
    old_rocket, new_rocket = build_vehicle(VehicleConfig.from_yaml(str(config))), compile_vehicle(load_v1(config))
    with pytest.raises(ValueError, match="pass the vehicle"):
        load_policy(tmp_path / "checkpoints" / "best.pt")
    controller = load_policy(tmp_path / "checkpoints" / "best.pt", new_rocket).double()

    n = 40
    quat = quat_exp(0.3 * torch.randn(n, 3, dtype=F64) * torch.tensor([1.0, 1.0, 0.0]))
    omega, time = torch.randn(n, 3, dtype=F64), 0.5 + 2.7 * torch.rand(n, 1, dtype=F64)
    state = torch.zeros(n, 15)
    state[:, 3:7], state[:, 10:13] = quat, omega
    torque = v1(state, torch.tensor([0.0, 0.0, 0.0, 1.0]))
    nav = navigation(n)
    nav.time, nav.quat, nav.omega = time, quat, omega
    command, _ = controller(nav, upright(n), controller.initial_memory(n, dtype=F64))
    # The old rocket moves its nozzle toward the angle that this torque asks for, with a lag.
    thrust = old_rocket.gimbal.motor.get_thrust(time.float())
    lever = (old_rocket.gimbal.gimbal_location[2] - old_rocket.mass_properties.get_dynamics(time.float())[2][:, 2:3]).abs()
    angles = torch.cat([-torque[:, 1:], torque[:, :1]], dim=-1) / (thrust * lever)
    torch.testing.assert_close(command.float(), angles, rtol=0.02, atol=1e-4)


def test_rotation_of_heading_axes_is_the_untilted_body_frame():
    """The features' axes are the rows of the body's rotation matrix once the tilt is taken out."""
    heading = torch.tensor([[0.0, 0.0, 0.7]], dtype=F64)
    observer = Observer(["velocity"], actions=2, dt=DT).double()
    velocity = torch.tensor([[1.0, -2.0, 3.0]], dtype=F64)
    nav = navigation(velocity=velocity[0].tolist())
    nav.quat = quat_exp(heading)
    obs, _ = observer(nav, upright(), torch.zeros(1, 1, dtype=F64), torch.zeros(1, observer.memory_size, dtype=F64))
    torch.testing.assert_close(10.0 * obs, matvec(quat_to_matrix(nav.quat).transpose(1, 2), velocity))


# --- polar mounts ------------------------------------------------------------------------------------


def polar(**mount):
    return MountFacts(**{"rest": 0.0, "low": math.radians(-90), "high": math.radians(78), "rate": math.radians(410), "hold": math.radians(0.25),
                         "overrun": math.radians(20), **mount})


def test_mount_motion_turns_and_tilts_as_told():
    motion = MountMotion(polar(), math.radians(8), DT)
    memory = motion.initial_memory(1, dtype=F64)
    nothing = (navigation(), upright(), torch.zeros(1, 1, dtype=F64))
    for _ in range(5):
        angles, memory = motion(torch.tensor([[1.0, -0.5]], dtype=F64), *nothing, memory)
    turned = 5 * math.radians(410) * DT
    assert float(memory) == pytest.approx(turned, rel=2e-3)
    np.testing.assert_allclose(angles[0], [-math.radians(4) * math.cos(float(memory)), -math.radians(4) * math.sin(float(memory))], atol=1e-12)
    for _ in range(50):
        angles, memory = motion(torch.tensor([[1.0, 0.0]], dtype=F64), *nothing, memory)
    assert float(memory) == pytest.approx(math.radians(78))            # it stops there,
    assert float(angles.norm()) > math.radians(0.25)                   # and no tilt at all would leave the direction open


def test_mount_motion_can_follow_a_deflection():
    """Asked for what someone else commands, it turns the shorter way and gets there, across a stop as well."""
    motion = MountMotion(polar(), math.radians(8), DT)
    nothing = (navigation(), upright(), torch.zeros(1, 1, dtype=F64))
    for direction in (30.0, 140.0, -60.0, -170.0):
        wanted = math.radians(3) * torch.tensor([[math.cos(math.radians(direction)), math.sin(math.radians(direction))]], dtype=F64)
        memory = motion.initial_memory(1, dtype=F64)
        for _ in range(40):
            angles, memory = motion(motion.invert(wanted, *nothing, memory), *nothing, memory)
        np.testing.assert_allclose(angles, wanted, atol=1e-6)


def test_only_a_mount_policy_knows_the_mount():
    facts = vehicle_facts(atlas(), dt=DT)
    with pytest.raises(ValueError, match="crossed axes"):
        build_interface(PolicyNetSpec(action="mount"), facts)
    with pytest.raises(ValueError, match="only a policy with the action 'mount'"):
        build_interface(PolicyNetSpec(observations=["mount_rotation"]), replace(facts, mount=polar()))


def test_a_mount_policy_starts_as_the_controller_it_corrects():
    """An untouched correction flies like the controller itself, as the flight software would have it turn the mount."""
    interface = PolicyInterface(PolicyNetSpec(action="mount", residual_base=PidSpec()), replace(vehicle_facts(atlas(), dt=DT), mount=polar()), Steady())
    nav, ref = navigation(), upright()
    memory = interface.initial_memory(1, dtype=F64)
    for _ in range(40):
        _, memory = interface.observe(nav, ref, memory)
        command, memory = interface.command(torch.zeros(1, 2, dtype=F64), nav, ref, memory)
    np.testing.assert_allclose(command[0, :2], Steady.COMMAND, atol=1e-6)


class Steady(Controller):
    COMMAND = (0.02, 0.03)

    def forward(self, nav, ref, memory):
        return torch.tensor([self.COMMAND], dtype=F64), memory
