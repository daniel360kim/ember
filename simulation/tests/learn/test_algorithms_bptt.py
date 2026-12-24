"""Backpropagation through the simulator: is the gradient the gradient, and does following it lead to the best policy?"""

import math

import pytest
import torch
from known_problem import LINEAR, LinearRocket, gain_of, learner, slope_along
from small_runs import F64, atlas, lively_actor, make_env, training

from ember_sim.learn.algorithms import bptt as module
from ember_sim.learn.algorithms import make_algorithm
from ember_sim.learn.algorithms.bptt import tame
from ember_sim.sim.dispersion import usual_dispersions
from ember_sim.spec import AscentTask, BpttSpec, PolicyNetSpec


def test_gradient_of_a_window_matches_finite_differences_on_the_atlas(monkeypatch):
    """The objective the algorithm descends, through features, network, actuators and physics.

    Without free play and without sensors, whose resolution would be a staircase: both have gradients that are not exact on purpose.
    """
    monkeypatch.setattr(module, "_LOUDEST", math.inf)
    varied = usual_dispersions(atlas().configurations[0].built.geometry)
    del varied.parameters["gimbal_backlash"]
    policy = PolicyNetSpec(hidden=[8], observations=["attitude_error", "body_rate", "previous_action"])
    env = make_env(training(AscentTask(start="flight"), envs=2, policy=policy, randomization=varied), atlas(free_play=False), dtype=F64)
    actor = lively_actor(env)
    bptt = make_algorithm(BpttSpec(horizon=10), env, actor, iterations=1, generator=torch.Generator())

    def cost():
        bptt.obs = None
        env._generator = torch.Generator().manual_seed(5)
        return bptt.window()

    weights = list(actor.parameters())
    gradient = torch.autograd.grad(cost(), weights)
    torch.manual_seed(1)
    direction = [torch.randn_like(w) for w in weights]
    along = float(sum((g * d).sum() for g, d in zip(gradient, direction)))
    assert abs(along) > 1e-4
    assert along == pytest.approx(slope_along(cost, weights, direction), rel=1e-5)


def test_whole_episodes_count_once_and_from_their_beginning(monkeypatch):
    """The cost is that of one episode per rocket, although they end at different times and other episodes begin and end meanwhile."""
    monkeypatch.setattr(module, "_LOUDEST", math.inf)       # some of these rockets are about to be lost
    env = LinearRocket(8, length=25, limit=0.1, instability=12.0, dtype=F64)
    bptt = learner(BpttSpec(horizon=None), env, iterations=1)

    def episode():
        env._generator.manual_seed(3)
        return bptt.episode()

    loss = episode()
    env._generator.manual_seed(3)
    obs, first, total, steps, wins, others = env.reset(), torch.ones(8), torch.zeros(8, dtype=F64), 0, 0, 0
    while first.any():
        step = env.step(bptt.actor(obs, obs[:, :0])[0])
        over = step.terminated | step.truncated
        steps, wins, others = steps + int(first.sum()), wins + int((first * step.success).sum()), others + int(((1 - first) * over).sum())
        obs, total, first = step.obs, total + first * step.cost, first * ~over
    assert 0 < wins < 8 and others > 0
    torch.testing.assert_close(loss, total.mean())
    assert bptt.env_steps == steps and bptt.episodes.metrics() == pytest.approx(
        {"cost": loss.item(), "reward": steps / 8 * env.dt - loss.item(), "episode_length": steps / 8, "success_rate": wins / 8})
    weight = bptt.actor.head.weight
    gradient = torch.autograd.grad(loss, weight)[0]
    assert float(gradient[0, 1]) == pytest.approx(slope_along(episode, [weight], [torch.tensor([[0.0, 1.0, 0.0]], dtype=F64)]), rel=1e-6)


@pytest.mark.parametrize("horizon, iterations", [(20, 60), (None, 30)], ids=["window", "episode"])
def test_it_finds_the_best_feedback_of_an_unstable_rocket(horizon, iterations):
    """Against the Riccati equation, starting without any feedback. An unguided rocket has no finite value at all."""
    env = LinearRocket(64, instability=12.0)
    bptt = learner(BpttSpec(horizon=horizon, learning_rate=0.15), env, iterations=iterations)
    for i in range(iterations):
        metrics = bptt.iterate(i)
    assert env.mean_cost(gain_of(bptt.actor), 0.99) < 1.06 * env.mean_cost(env.best_gain(0.99), 0.99)
    assert metrics["learning_rate"] == pytest.approx(0.015) and metrics["success_rate"] == 1.0
    assert metrics["cost"] + metrics["reward"] == pytest.approx(metrics["episode_length"] * env.dt, rel=1e-4)


def test_one_wild_rocket_does_not_steer_the_others():
    gradient = torch.tensor([[1.0, 0.0], [0.0, -2.0], [3.0, 4.0], [1e12, 1e12], [math.nan, 1.0], [math.inf, 0.0], [2.0, 0.0]])
    tamed = tame(gradient)
    torch.testing.assert_close(tamed[[0, 1, 2, 6]], gradient[[0, 1, 2, 6]])
    assert not tamed[4:6].any()
    assert float(tamed[3].norm()) == pytest.approx(10 * 2.0) and tamed[3, 0] == tamed[3, 1] > 0, "2 is the median of 1, 2, 2, 5 and a huge number"


def test_rockets_without_any_say_do_not_silence_the_others():
    """Before ignition a command changes nothing. When most rockets are still waiting, the median must not be zero."""
    gradient = torch.zeros(8, 2)
    gradient[2] = torch.tensor([3.0, 0.0])
    assert torch.equal(tame(gradient), gradient) and not tame(torch.zeros(4, 2)).any()


class Breaking(LinearRocket):
    """The first rocket has infinite slopes, the way an overflow or a division by zero in the physics would show."""

    def step(self, action):
        result = super().step(action)
        nothing = (action[:1, 0] * 0.0).sqrt()
        result.cost = result.cost + torch.cat([nothing, torch.zeros(self.num_envs - 1)])
        return result


def test_infinite_slopes_of_a_single_rocket_are_ignored():
    env = Breaking(16, instability=12.0)
    bptt = learner(BpttSpec(horizon=5), env, LINEAR, iterations=2)
    before = bptt.actor.head.weight.clone()
    metrics = bptt.iterate(0)
    assert 0 < metrics["gradient_norm"] < math.inf
    assert torch.isfinite(bptt.actor.head.weight).all() and not torch.equal(before, bptt.actor.head.weight)
