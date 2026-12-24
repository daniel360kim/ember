"""The vectorised environment: gradients, resets, reproducibility, and agreement with a flight."""

import math
import warnings

import numpy as np
import pytest
import torch
from small_runs import CONFIGS, F64, NOMINAL, atlas, lively_actor, make_env, training

from ember_sim.control.pid import PidController
from ember_sim.core.math3d import tilt_angle
from ember_sim.core.state import S
from ember_sim.dynamics.compiled import CompiledPlant
from ember_sim.learn.env import Dynamics, GraphDynamics, RocketVecEnv, build_vehicle, compiling_pays
from ember_sim.learn.policy import ActorNet
from ember_sim.runs import Snapshot
from ember_sim.sim.adaptive import integrate
from ember_sim.sim.assemble import build_loop
from ember_sim.sim.dispersion import usual_dispersions
from ember_sim.sim.flight import FlightSimulator
from ember_sim.spec import AscentTask, LandingTask, LaunchSpec, PidSpec, PolicyNetSpec, SimulationSpec
from ember_sim.studio.configs import load_job


def rollout_cost(env, actor, steps, seed=3):
    obs, memory, cost = env.reset(torch.Generator().manual_seed(seed)), actor.initial_memory(env.num_envs, dtype=env.dtype), 0.0
    for _ in range(steps):
        action, memory = actor(obs, memory)
        step = env.step(action)
        obs, cost = step.obs, cost + step.cost.sum()
    return cost


#: Episodes on the brink, so that some end within a few steps
SHAKY = AscentTask(start="flight", initial_tilt_deg=9.5, initial_rate_deg_s=120.0, max_tilt_deg=10.0)
#: Landings that light the motor within the first ticks
LANDING = LandingTask(altitude=(10.0, 10.5), descent_speed=(13.0, 13.5), initial_tilt_deg=2.0, ignition_authority=0.2)


@pytest.mark.parametrize("task, policy, steps", [
    (AscentTask(start="pad"), PolicyNetSpec(hidden=[8], action="gimbal_rate", observations=["attitude_error", "body_rate", "attitude_integral"]), 18),
    (LANDING, PolicyNetSpec(type="gru", hidden=[8], observations=["attitude_error", "altitude", "velocity", "burn_fraction", "previous_action"]), 22),
], ids=["ascent", "landing"])
def test_gradients_match_finite_differences(task, policy, steps):
    """From the summed cost through sensors, features, network, actuator chain and physics to every weight.

    Without free play in the linkage, whose gradient is deliberately not the exact one.
    """
    varied = usual_dispersions(atlas().configurations[0].built.geometry)
    del varied.parameters["gimbal_backlash"]
    env = make_env(training(task, envs=2, policy=policy, randomization=varied), atlas(task.type, free_play=False), dtype=F64)
    actor = lively_actor(env)
    weights = list(actor.parameters())
    gradient = torch.autograd.grad(rollout_cost(env, actor, steps), weights)
    torch.manual_seed(1)
    direction = [torch.randn_like(w) for w in weights]
    along = float(sum((g * d).sum() for g, d in zip(gradient, direction)))
    ends = []
    with torch.no_grad():
        for sign in (1, -1):
            for w, d in zip(weights, direction):
                w.add_(sign * 1e-6 * d)
            ends.append(float(rollout_cost(env, actor, steps)))
            for w, d in zip(weights, direction):
                w.sub_(sign * 1e-6 * d)
    assert abs(along) > 1e-3
    assert along == pytest.approx((ends[0] - ends[1]) / 2e-6, rel=1e-5)


def test_commands_within_the_free_play_can_still_be_learned_from():
    """An untrained policy moves the nozzle less than the linkage has play. Were the gradient zero there, it would stay so."""
    env = make_env(training(AscentTask(start="flight"), randomization=NOMINAL))
    env.reset()
    actions = [torch.full((4, 2), 1e-3, requires_grad=True) for _ in range(12)]
    tilt = sum(env.step(a).terms["tilt"].sum() for a in actions)
    assert env.state.x[:, S.GIMBAL].abs().max() == 0.0, "the nozzle has not moved"
    assert all(g.abs().min() > 0 for g in torch.autograd.grad(tilt, actions[:4]))


def test_no_gradient_crosses_a_reset():
    """Costs of a new episode must not depend on what was done in the one before."""
    env = make_env(training(SHAKY, envs=12))
    env.reset()
    actions, costs, over = [], [], []
    for _ in range(9):
        actions.append(torch.zeros(env.num_envs, env.act_dim, requires_grad=True))
        step = env.step(actions[-1])
        costs.append(step.cost)
        over.append(step.terminated | step.truncated)
    over = torch.stack(over)
    ended = over.any(0)
    assert ended.any() and not ended.all()
    for row in range(env.num_envs):
        last = int(over[:, row].long().argmax()) if ended[row] else len(costs) - 1
        after = [c[row] for c in costs[last + 1:]]
        if after:       # a new episode has begun
            leaked = torch.autograd.grad(sum(after), actions[: last + 1], retain_graph=True, allow_unused=True)
            assert all(g is None or not g[row].any() for g in leaked)
    alive = int((~ended).long().argmax())
    reach = torch.autograd.grad(costs[-1][alive], actions[0])[0]
    assert reach[alive].any() and not reach[torch.arange(env.num_envs) != alive].any(), "the first action matters to the end, for its own rocket only"


def test_detach_cuts_the_graph_and_keeps_the_flight():
    env = make_env(training(envs=2))
    env.reset()
    action = torch.full((2, 2), 0.1, requires_grad=True)
    before = env.step(action).obs
    after = env.detach()
    assert before.requires_grad and torch.equal(before, after)
    assert not env.step(torch.zeros(2, 2)).cost.requires_grad


def fly(env, seed, steps=6):
    generator, numbers = torch.Generator().manual_seed(9), []
    env.reset(torch.Generator().manual_seed(seed))
    for _ in range(steps):
        step = env.step(torch.randn(env.num_envs, env.act_dim, generator=generator))
        numbers.append(torch.cat([step.obs.flatten(), step.reward, step.final_obs.flatten()]))
    return torch.stack(numbers)


def test_a_seed_fixes_every_number_and_an_evaluation_disturbs_nothing(tmp_path):
    env = make_env(training(SHAKY, envs=8, estimator="noisy", snapshot_envs=3))
    actor = lively_actor(env)
    first = fly(env, seed=1)
    metrics, record = env.snapshot(actor, 5, seed=4)
    assert torch.equal(first, fly(env, seed=1)) and not torch.equal(first, fly(env, seed=2))

    env.reset(torch.Generator().manual_seed(1))
    env.step(torch.zeros(8, 2))
    state, noise = env.state, env._generator.get_state()
    again, _ = env.snapshot(actor, 5, seed=4)
    assert env.state is state and torch.equal(env._generator.get_state(), noise)
    assert again == metrics and env.snapshot(actor, 5, seed=5)[0] != metrics
    assert record.position.shape == (len(record.time), 3, 3) and record.alive[0].all()
    assert set(np.unique(record.outcome)) <= {0, 1, 2}
    record.save(tmp_path / "0.npz")
    loaded = Snapshot.load(tmp_path / "0.npz")
    np.testing.assert_allclose(loaded.position, record.position, rtol=1e-6)
    assert loaded.meta["vehicle"] == "Atlas" and loaded.meta["success_rate"] == metrics["success"] and set(loaded.channels) == {"tilt", "reward", "flight_time"}
    assert atlas().plant.mass.air_mass.dtype == F64, "the vehicle given to an environment stays as it was"


def test_step_result_adds_up():
    env = make_env(training(SHAKY, envs=16))
    env.reset()
    weights, seen = env.task.weights, 0
    for _ in range(8):
        step = env.step(torch.full((16, 2), 0.5))
        over = step.terminated | step.truncated
        torch.testing.assert_close(sum(step.terms.values()), step.cost)
        torch.testing.assert_close(step.reward + step.cost, torch.full((16,), weights.alive * env.dt))
        assert torch.equal(step.terms["failure"] > 0, step.terminated)
        assert torch.equal((step.obs != step.final_obs).any(-1), over), "obs belongs to the new episode exactly where one has ended"
        assert (step.terms["final"][~over] == 0).all()
        seen += int(over.sum())
    assert seen > 0
    assert float(step.terms["gimbal"][0]) == pytest.approx(weights.gimbal * 2 * 0.5**2 * env.dt)


def test_difficulty_scales_starts_and_randomisation():
    env = make_env(training(AscentTask(start="flight"), envs=64))
    env.set_difficulty(0.0)
    env.reset()
    assert tilt_angle(env.state.x[:, S.QUAT]).max() < 2e-3 and env.state.x[:, S.OMEGA].abs().max() < 1e-6
    assert (env.state.ctx.ep.thrust_scale == 1.0).all() and env.state.ctx.ep.gust_seed.std() > 0.2
    env.set_difficulty(1.0)
    env.reset()
    assert float(tilt_angle(env.state.x[:, S.QUAT]).max()) == pytest.approx(math.radians(5.0), rel=0.1)
    assert float(env.state.ctx.ep.thrust_scale.std()) == pytest.approx(0.1 / math.sqrt(12), rel=0.25)
    with pytest.raises(ValueError, match="0 to 1"):
        env.set_difficulty(3.0)


def test_pd_control_keeps_the_atlas_upright_and_no_control_does_not():
    """Half of the rockets fly with the firmware's PID structure without its integral, half with a fixed nozzle. With the
    usual spreads these gains lose about one in twenty."""
    env = make_env(training(AscentTask(start="flight", max_tilt_deg=30.0), envs=32, estimator="noisy"))
    env.reset()
    pd = PidController.from_spec(PidSpec(ki=0.0), atlas(), dt=env.dt).to(env.dtype).requires_grad_(False)
    memory, steered = pd.initial_memory(32), torch.arange(32) < 16
    losses, arrivals = torch.zeros(32), torch.zeros(32)
    with torch.no_grad():
        for _ in range(110):
            command, memory = pd(env.state.nav, env.state.ref, memory)
            step = env.step(env.label(command) * steered[:, None])
            memory = memory * ~(step.terminated | step.truncated)[:, None]
            losses += step.terminated
            arrivals += step.success
            assert torch.equal(step.success, step.truncated), "burnout ends an ascent well, and only burnout does"
    assert losses[steered].sum() < 2 and arrivals[steered].sum() > 3
    assert losses[~steered].sum() > 10


def test_steps_follow_the_adaptive_integrator_for_the_same_commands():
    """Four different rockets in mid-flight, a random command every tick, against Dormand-Prince at 1e-9."""
    env = make_env(training(AscentTask(start="flight")), dtype=F64)
    env.reset()
    s, plant, chain = env.state, env.plant, env.loop.chain
    t, x, ctx, pipeline = s.t, s.x, s.ctx, s.loop.chain
    noise = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(8):
            env.step(2.0 * torch.rand(4, 2, generator=noise, dtype=F64) - 1.0)
            u, pipeline = chain(env.state.loop.command, ctx.ep, pipeline)
            end = integrate(lambda t, x, ctx: plant(t, x, u, ctx), t, x, ctx, t_end=t + env.dt, rtol=1e-9, atol=1e-11, layout=plant.layout)  # noqa: B023
            t, x = end.t, end.x
    ours = env.state.x
    assert x[:, S.OMEGA].abs().max() > 0.1, "the commands should have shaken the rockets"
    for block, tolerance in ((S.POS, 1e-6), (S.QUAT, 1e-6), (S.VEL, 1e-5), (S.OMEGA, 1e-4), (S.GIMBAL, 2e-5)):
        torch.testing.assert_close(ours[:, block], x[:, block], rtol=0, atol=tolerance)


def test_environment_and_flight_simulator_fly_the_same_policy():
    """From ignition on the pad through liftoff. The simulator releases the rocket at the exact moment and accounts
    for the fraction of a millimetre by which its centre of mass has risen until then."""
    policy = PolicyNetSpec(hidden=[8], observations=["attitude_error", "body_rate", "previous_action"])
    env = make_env(training(AscentTask(start="pad"), envs=1, policy=policy), dtype=F64)
    actor = lively_actor(env)
    obs = env.reset(torch.Generator().manual_seed(2))
    start, ep = env.state.x[0], env.state.ctx.ep
    roll = 2.0 * math.atan2(float(start[5]), float(start[6]))
    seconds, memory = 0.7, actor.initial_memory(1)
    with torch.no_grad():
        for _ in range(round(seconds / env.dt)):
            action, memory = actor(obs, memory)
            obs = env.step(action).obs

    loop = build_loop(atlas(), estimator=env.spec.estimator, guidance=env.task.guidance, controller=env.controller(actor))
    settings = SimulationSpec(rtol=1e-6, stop="time", t_max=seconds, output_rate=100)
    flight = FlightSimulator(atlas(), settings, LaunchSpec(mode="pad", roll_deg=math.degrees(roll)), loop).fly(ep)[0]
    x, nozzle = env.state.x[0], env.state.x[0, S.GIMBAL] * ep.gimbal_gain[0] + ep.gimbal_bias[0]
    assert float(x[2] - start[2]) > 0.3 and float(tilt_angle(x[None, S.QUAT])) > 0.05, "it should have left the pad and be tilting"
    for channel, ours, tolerance in (("position", x[S.POS], 4e-3), ("velocity", x[S.VEL], 1e-2), ("quaternion", x[S.QUAT], 1e-3), ("omega", x[S.OMEGA], 5e-3), ("gimbal", nozzle, 1e-3)):
        np.testing.assert_allclose(flight.data[channel][-1], ours, atol=tolerance, err_msg=channel)


def test_a_diverged_rocket_is_lost_and_the_others_fly_on():
    env = make_env(training(envs=3))
    env.reset()
    env.state.x[1, S.OMEGA] = math.nan
    step = env.step(torch.zeros(3, 2))
    assert step.terminated.tolist() == [False, True, False]
    assert torch.isfinite(step.cost).all() and torch.isfinite(step.obs).all() and torch.isfinite(env.state.x).all()


def test_physics_steps_too_long_for_a_bending_airframe_are_refused():
    spec = training(envs=2, randomization=NOMINAL)
    spec.vehicle.structure.flexible = True
    vehicle = build_vehicle(spec)
    with pytest.raises(ValueError, match="lower sim_dt to 0.0025 or less, or switch off structure.flexible"):
        make_env(spec, vehicle)
    env = make_env(spec.model_copy(update={"sim_dt": 0.002}), vehicle)
    env.reset()
    for _ in range(6):
        step = env.step(torch.ones(2, 2))
    assert env.substeps == 5 and not step.terminated.any() and env.state.x[:, env.plant.layout["flex"]].any()


def test_only_long_runs_are_compiled():
    long, short = training(envs=512, iterations=200), training(envs=64, iterations=2)
    assert compiling_pays(long, 200 * 32 * 5) and not compiling_pays(short, 2 * 32 * 5)
    assert not compiling_pays(training(envs=512, max_minutes=0.5), 1e9)
    assert type(make_env(short, compile="auto").dynamics) is Dynamics


def one_step(dynamics, state, generator):
    """Everything the environment asks of its dynamics, with gradients and without."""
    x = state.x + 0.02 * torch.randn(state.x.shape, generator=generator)
    u = 0.02 * torch.randn(len(x), 2, generator=generator)
    with torch.no_grad():
        out, quiet = dynamics.evaluate(state.t, x, u, state.ctx), dynamics.step(state.t, x, u, state.ctx, 0.01)
    leaves = [x.requires_grad_(True), u.requires_grad_(True)]
    loud = dynamics.step(state.t, *leaves, state.ctx, 0.01)
    return [out.xdot, out.specific_force_b, out.mass.cg, quiet, loud.detach(), *torch.autograd.grad(loud.square().sum(), leaves)]


@pytest.mark.slow
@pytest.mark.parametrize("task", [AscentTask(start="flight"), LANDING], ids=["ascent", "landing"])
def test_native_dynamics_agree_with_eager_ones(task):
    env = make_env(training(task, envs=8), compile=True)
    assert isinstance(env.dynamics, CompiledPlant)
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # it says so when it gives up
        env.reset()
        fast = one_step(env.dynamics, env.state, torch.Generator().manual_seed(0))
        on_the_pad = make_env(training(AscentTask(start="pad")), compile=True)
        on_the_pad.reset()
        on_the_pad.step(torch.full((4, 2), 0.1, requires_grad=True)).cost.sum().backward()
    for a, b in zip(fast, one_step(Dynamics(env.plant), env.state, torch.Generator().manual_seed(0))):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_eager_dynamics_take_over_when_torch_compile_fails(monkeypatch):
    def broken(*_):
        raise RuntimeError("no C++ compiler")

    monkeypatch.setattr(torch, "compile", lambda *a, **k: broken)
    env = make_env(training(envs=2))
    env.dynamics = GraphDynamics(env.plant, 2, lights_motor=False)
    with pytest.warns(UserWarning, match="no C\\+\\+ compiler"):
        env.reset()
    env.step(torch.zeros(2, 2))
    assert env.dynamics.batch is None


@pytest.mark.slow
def test_graph_dynamics_agree_with_eager_ones():
    """Meant for graphics cards, but the processor can run it, too."""
    env = make_env(training(LANDING, envs=4))
    env.reset()
    graph = GraphDynamics(env.plant, 4, lights_motor=True)
    slow, fast = (one_step(d, env.state, torch.Generator().manual_seed(0)) for d in (env.dynamics, graph))
    assert graph.batch == 4, "it has not given up"
    for a, b in zip(fast, slow):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("file", sorted((CONFIGS / "training").glob("*.yaml")), ids=lambda f: f.stem)
def test_example_configurations_fly(file):
    """The files as the command line reads them, with fewer rockets."""
    spec = load_job("train", file, ["num_envs=3", "device=cpu"])
    env = RocketVecEnv(spec, compile=False)
    obs, actor = env.reset(), ActorNet(spec.policy, env.obs_dim, env.act_dim)
    step = env.step(actor(obs, actor.initial_memory(3))[0])
    assert torch.isfinite(step.obs).all() and not step.terminated.any()
    assert step.obs.shape == (3, env.obs_dim) and 300 < env.max_episode_steps < 700
