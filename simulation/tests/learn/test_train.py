"""Training runs: what they leave behind, how they stop, go on and fail, and that the presets learn to fly."""

import math

import pytest
import torch
from known_problem import LinearRocket, learner
from small_runs import CONFIGS, F64, atlas, make_env, training

from ember_sim.jobs import create_job, execute
from ember_sim.learn import train as module
from ember_sim.learn.algorithms import make_algorithm
from ember_sim.learn.env import build_vehicle
from ember_sim.learn.policy import ActorNet, load_policy, read_checkpoint
from ember_sim.learn.train import Trainer
from ember_sim.runs import RunStore, Snapshot
from ember_sim.spec import AscentTask, BpttSpec, NoController, PidSpec, PolicyNetSpec, PpoSpec, ShacSpec
from ember_sim.studio.configs import load_job

FIGURES = {"cost", "success_rate", "tilt_mean", "tilt_p95", "tilt_final"}
#: Some of these rockets topple within the tenth of a second that an episode lasts here.
SHAKY = AscentTask(start="flight", initial_tilt_deg=9.0, initial_rate_deg_s=120.0, max_tilt_deg=11.0)


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A run folder, and environments on a shared vehicle whose episodes are short."""

    def short_flights(spec, base_dir=None):
        env = make_env(spec)
        env.max_episode_steps = 8
        return env

    monkeypatch.setattr(module, "RocketVecEnv", short_flights)
    return RunStore(tmp_path)


def small(algorithm=None, **kw):
    settings = {"envs": 6, "iterations": 3, "eval_every": 2, "eval_episodes": 8, "snapshot_envs": 3, "policy": PolicyNetSpec(hidden=[8]), "estimator": "noisy", **kw}
    return training(SHAKY, algorithm=algorithm or BpttSpec(horizon=6, learning_rate=0.02), **settings)


def go(store, spec):
    run = create_job(store, "train", spec)
    return run, execute(run)


# --- results ------------------------------------------------------------------------------------------


def test_a_run_leaves_its_results_behind(store):
    spec = small(ShacSpec(horizon=6))
    run, summary = go(store, spec)
    rows = run.metrics()
    assert [r["iteration"] for r in rows] == [0, 1, 2, 3] and [r["env_steps"] for r in rows] == [0, 36, 72, 108]
    assert {"steps_per_second", "cost", "reward", "episode_length", "success_rate", "actor_loss", "gradient_norm", "learning_rate"} <= rows[-1].keys()
    evaluated = {r["iteration"]: {name: r[f"eval_{name}"] for name in FIGURES} for r in rows if "eval_cost" in r}
    assert list(evaluated) == [0, 2, 3] == run.snapshots(), "at the start, every second iteration, and at the end"

    best = min(evaluated, key=lambda i: evaluated[i]["cost"])
    assert summary["best"] == {"iteration": best, **evaluated[best]} and run.info["summary"] == summary and run.info["status"] == "done"
    assert summary["cost"] == evaluated[best]["cost"] and summary["iterations"] == 3 and summary["env_steps"] == 108
    assert summary["goal"] == "held", "what the rate of success counts"
    assert set(summary["reference"]) == {"unguided", "pid"} and all(set(r) == FIGURES for r in summary["reference"].values())
    for r in evaluated.values():
        assert 0 < r["tilt_mean"] < r["tilt_p95"] < 13.0 and r["tilt_final"] <= r["tilt_mean"]

    flights = Snapshot.load(run.path / "rollouts" / "3.npz")
    assert flights.position.shape[1:] == (3, 3) and flights.meta["iteration"] == 3 and flights.meta["vehicle"] == "Atlas"

    # The checkpoint, loaded as a flight controller would be and flown through the evaluation again, scores what the run says.
    assert run.checkpoints() == ["best.pt", "last.pt"] and read_checkpoint(run.path / "checkpoints" / "best.pt")["extra"]["iteration"] == best
    controller = load_policy(run.id, store=store)
    again = module.RocketVecEnv(spec).snapshot(controller.actor, spec.eval_episodes, module._EVALUATION_SEED)[0]
    assert again["cost"] == pytest.approx(summary["cost"], rel=1e-5) and again["tilt_max_p95_deg"] == pytest.approx(summary["tilt_p95_deg"], rel=1e-5)


def test_all_runs_are_judged_by_the_same_flights(store):
    """The seed of a run decides what it is trained on, not how it is graded."""
    (one, first), (other, second) = (go(store, small(max_minutes=1e-6, seed=seed)) for seed in (1, 2))
    assert first["reference"] == second["reference"]
    untrained = [load_policy(run.id, store=store).actor.head.weight for run in (one, other)]
    assert not torch.equal(*untrained), "each run starts from a network of its own"


def test_references_fly_what_they_are_called(store):
    """The unguided rocket against a policy that does nothing; the PID against its own commands, given as actions."""
    env = module.RocketVecEnv(small())
    trainer = Trainer(env.spec, store.create("train", "t", env.spec), env)
    idle = ActorNet(env.spec.policy, env.obs_dim, env.act_dim)
    torch.nn.init.zeros_(idle.head.weight)
    assert trainer.fly_controller(NoController()) == trainer._fly(env, idle)[0]
    steered, still = trainer.fly_controller(PidSpec()), trainer.fly_controller(NoController())
    assert steered["cost"] < still["cost"] and steered["tilt_final"] < still["tilt_final"]


# --- budget -------------------------------------------------------------------------------------------


def test_the_first_limit_that_is_reached_ends_a_run(store):
    run, summary = go(store, small(iterations=50, eval_every=100, eval_episodes=2, max_env_steps=70, max_minutes=60))
    assert summary["iterations"] == 2 and "eval_cost" in run.metrics()[-1], "36 steps per iteration; the last policy is evaluated in any case"
    assert run.info["status"] == "done" and run.info["progress"] == 1.0
    run, summary = go(store, small(eval_episodes=2, max_minutes=1e-6))
    assert summary["iterations"] == 0 and len(run.metrics()) == 1 and summary["best"]["iteration"] == 0


def test_randomisation_grows_over_the_ramp(store, monkeypatch):
    seen = []
    advance = Trainer.advance
    monkeypatch.setattr(Trainer, "advance", lambda self: (advance(self), seen.append(self.env.difficulty))[0])
    go(store, small(BpttSpec(horizon=2), iterations=4, randomization_ramp=2, eval_every=100, eval_episodes=2))
    assert seen == [0.0, 0.5, 1.0, 1.0]


# --- going on -----------------------------------------------------------------------------------------


def test_a_stopped_run_goes_on_where_it_was(store, monkeypatch):
    advance = Trainer.advance

    def stop_in_the_second(self):
        row = advance(self)
        if self.iteration == 2 and not self.run.should_stop():
            self.run.request_stop()
        return row

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "advance", stop_in_the_second)
        run, first = go(store, small(iterations=4, eval_every=3))
    assert run.info["status"] == "stopped" and first["iterations"] == 2 and "eval_cost" in run.metrics()[-1]
    second = execute(store.get(run.id))
    rows = run.metrics()
    assert run.info["status"] == "done" and [r["iteration"] for r in rows] == [0, 1, 2, 3, 4]
    assert all(a["wall_time"] < b["wall_time"] for a, b in zip(rows, rows[1:])), "the clock goes on as well"
    assert second["env_steps"] == 2 * first["env_steps"] and second["minutes"] >= first["minutes"] and second["reference"] == first["reference"]
    assert second["best"]["cost"] <= first["best"]["cost"]
    assert any("continuing after iteration 2" in m["text"] for m in run.messages())


@pytest.mark.parametrize("spec", [BpttSpec(horizon=5), ShacSpec(horizon=5), PpoSpec(horizon=8)], ids=lambda s: s.type)
def test_the_state_of_an_algorithm_is_complete(spec, tmp_path):
    """Written to a file and read into a fresh algorithm, it goes on exactly as the original does."""

    def one_more(algorithm):
        algorithm.obs = None
        algorithm.env._generator = torch.Generator().manual_seed(11)
        algorithm.generator.manual_seed(12)
        return algorithm.iterate(7), algorithm.actor.head.weight.detach().clone()

    original = learner(spec, LinearRocket(16, dtype=F64), iterations=20)
    for i in range(7):
        original.iterate(i)
    torch.save({"actor": original.actor.state_dict(), "state": original.state_dict()}, tmp_path / "state.pt")
    copy = learner(spec, LinearRocket(16, dtype=F64), iterations=20, seed=5)
    saved = torch.load(tmp_path / "state.pt", weights_only=True)
    copy.actor.load_state_dict(saved["actor"])
    copy.load_state_dict(saved["state"])
    (expected, weights), (metrics, same) = one_more(original), one_more(copy)
    assert torch.equal(weights, same)
    assert {k: v for k, v in metrics.items() if k not in ("cost", "reward", "episode_length", "success_rate")} == {
        k: v for k, v in expected.items() if k not in ("cost", "reward", "episode_length", "success_rate")}, "all but the averages over earlier episodes"


def test_a_run_can_start_from_the_policy_of_another(store):
    """Its first evaluation is the best one of the other run. The same algorithm also takes over its optimiser."""
    before, summary = go(store, small(iterations=1))
    for algorithm, taken in ((None, True), (PpoSpec(horizon=4), False)):
        run, _ = go(store, small(algorithm, init_from=before.id, max_minutes=1e-6))
        assert run.metrics()[0]["eval_cost"] == pytest.approx(summary["best"]["cost"], rel=1e-5)
        assert ["with the state of bptt" in m["text"] for m in run.messages()] == [taken]
    with pytest.raises(ValueError, match=r"hidden is \[8\], not \[16\]; observations is .*same 'policy' section"):
        go(store, small(init_from=str(before.path / "checkpoints" / "last.pt"), policy=PolicyNetSpec(hidden=[16], observations=["attitude_error"])))


# --- going wrong ------------------------------------------------------------------------------------------


def test_divergence_ends_the_run_and_keeps_the_last_good_policy(store, monkeypatch):
    advance = Trainer.advance

    def poisoned(self):
        if self.iteration == 2:
            with torch.no_grad():
                self.actor.head.bias[0] = math.inf
        return advance(self)

    monkeypatch.setattr(Trainer, "advance", poisoned)
    run = create_job(store, "train", small(iterations=5, eval_every=2))
    with pytest.raises(RuntimeError, match="diverged in iteration 3: .* finite.*last.pt.*smaller step size"):
        execute(run)
    assert run.info["status"] == "failed" and "diverged in iteration 3" in run.info["error"]
    saved = read_checkpoint(run.path / "checkpoints" / "last.pt")
    assert saved["extra"]["iteration"] == 2 and all(torch.isfinite(w).all() for w in saved["actor"].values())
    assert run.info["summary"]["best"]["iteration"] <= 2 and "reference" in run.info["summary"], "what was known by then"


# --- presets -----------------------------------------------------------------------------------------------

PRESETS = [f for f in sorted((CONFIGS / "training").glob("*.yaml")) if load_job("train", f).algorithm.type in ("bptt", "shac", "ppo")]


@pytest.mark.parametrize("file", PRESETS, ids=lambda f: f.stem)
def test_presets_run(file):
    """One short iteration of each, with a handful of rockets."""
    spec = load_job("train", file, ["num_envs=4", "algorithm.horizon=3"])
    own = build_vehicle(spec) if spec.vehicle.name != "Atlas" else atlas(spec.task.type) if spec.task.type == "landing" else None
    env = make_env(spec, own)
    actor = ActorNet(spec.policy, env.obs_dim, env.act_dim)
    algorithm = make_algorithm(spec.algorithm, env, actor, iterations=1, generator=torch.Generator())
    metrics = algorithm.iterate(0)
    assert math.isfinite(metrics["gradient_norm"]) and algorithm.env_steps == 12


@pytest.mark.slow
@pytest.mark.parametrize("name, iterations", [("atlas_bptt", 30), ("atlas_shac", 40), ("atlas_ppo", 120)])
def test_presets_learn_to_fly(name, iterations, tmp_path):
    """From nothing to a policy that carries an aerodynamically unstable rocket through the burn, in wind, with noisy sensors and
    the usual spread of every parameter, at a lower cost than the PID with the gains of the firmware."""
    spec = load_job("train", CONFIGS / "training" / f"{name}.yaml", [f"iterations={iterations}", "eval_every=10", "eval_episodes=256", "snapshot_envs=0", "device=cpu"])
    _, summary = go(RunStore(tmp_path), spec)
    unguided, pid = summary["reference"]["unguided"], summary["reference"]["pid"]
    assert unguided["success_rate"] < 0.1 and pid["success_rate"] > 0.9
    assert summary["success_rate"] > 0.95 and summary["cost"] < pid["cost"]
    assert summary["env_steps"] == iterations * 32 * 256 < 1_000_000
