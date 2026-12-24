"""Short-horizon actor-critic: the objective of a window, the targets and the slopes of its critic, and what the two lead to."""

import math

import numpy as np
import pytest
import torch
from known_problem import LINEAR, LinearRocket, gain_of, learner, set_gain, slope_along
from small_runs import F64, atlas, lively_actor, make_env, training

from ember_sim.learn.algorithms import bptt, make_algorithm, shac
from ember_sim.learn.algorithms.critic import Critic, Moments, lambda_returns, standardised
from ember_sim.learn.policy import ActorNet
from ember_sim.sim.dispersion import usual_dispersions
from ember_sim.spec import AscentTask, PolicyNetSpec, ShacSpec


def believed(learning) -> None:
    """Let the actor listen to the critic from the first window on, and give that values and slopes at random."""
    for critic in (learning.critic, learning.target):
        critic.outputs.batches.fill_(shac._START)
    torch.nn.init.normal_(learning.target.net[-1].weight)


def test_gradient_of_a_window_with_its_value_matches_finite_differences_on_the_atlas(monkeypatch):
    monkeypatch.setattr(bptt, "_LOUDEST", math.inf)
    varied = usual_dispersions(atlas().configurations[0].built.geometry)
    del varied.parameters["gimbal_backlash"]        # like the resolution of sensors, a staircase without an exact gradient
    policy = PolicyNetSpec(hidden=[8], observations=["attitude_error", "body_rate", "previous_action"])
    env = make_env(training(AscentTask(start="flight"), envs=2, policy=policy, randomization=varied), atlas(free_play=False), dtype=F64)
    actor = lively_actor(env)
    learning = make_algorithm(ShacSpec(horizon=8), env, actor, iterations=1, generator=torch.Generator())
    believed(learning)

    def loss():
        learning.obs = None
        env._generator = torch.Generator().manual_seed(5)
        learning.generator.manual_seed(6)
        return learning.window(0.3)[0]

    weights = list(actor.parameters())
    gradient = torch.autograd.grad(loss(), weights)
    torch.manual_seed(1)
    direction = [torch.randn_like(w) for w in weights]
    along = float(sum((g * d).sum() for g, d in zip(gradient, direction)))
    assert abs(along) > 1e-3
    assert along == pytest.approx(slope_along(loss, weights, direction), rel=1e-5)


def test_episodes_that_end_within_a_window(monkeypatch):
    """Rocket by rocket: a loss ends the sum, a time-out adds the value of the last state, and a new episode starts undiscounted."""
    monkeypatch.setattr(bptt, "_LOUDEST", math.inf)
    gamma, horizon = 0.9, 24
    env = LinearRocket(40, length=15, limit=0.08, instability=12.0, dtype=F64)
    learning = learner(ShacSpec(horizon=horizon, gamma=gamma), env, iterations=1)
    believed(learning)
    seeds = lambda: (env._generator.manual_seed(3), learning.generator.manual_seed(4))  # noqa: E731
    steps = []
    fly = learning.fly
    monkeypatch.setattr(learning, "fly", lambda *args: steps.append(fly(*args)) or steps[-1])
    seeds()
    loss, _, _ = learning.window(0.3)

    total, lost, cut = 0.0, 0, 0
    for row in range(env.num_envs):
        discount = 1.0
        for t, step in enumerate(steps):
            total += discount * float(step.cost[row])
            discount *= gamma
            if step.terminated[row]:
                discount, lost = 1.0, lost + 1
            elif step.truncated[row] or t == horizon - 1:
                total += discount * float(learning.target(step.final_obs[row]))
                discount, cut = 1.0, cut + int(step.truncated[row])
    assert lost > 10 and cut > 10
    assert float(loss) == pytest.approx(total / env.num_envs, rel=1e-9)

    def again():
        learning.obs = None
        seeds()
        return learning.window(0.3)[0]

    gradient = torch.autograd.grad(loss, learning.actor.head.weight)[0]
    direction = torch.tensor([[0.3, -1.0, 0.5]], dtype=F64)
    assert float((gradient * direction).sum()) == pytest.approx(slope_along(again, [learning.actor.head.weight], [direction]), rel=1e-6)


def test_lambda_returns_are_the_mixture_they_are_defined_as():
    """TD(lambda) over a window of h steps: (1 - lam) sum lam^(k-1) G^k + lam^(h-1) G^h, with n-step returns G that stop where an episode ends."""
    generator = torch.Generator().manual_seed(0)
    signal, after = torch.randn(9, 30, generator=generator, dtype=F64), torch.randn(9, 30, generator=generator, dtype=F64)
    fate = torch.rand(9, 30, generator=generator)
    terminated, truncated = fate < 0.1, fate > 0.9
    gamma, lam = 0.93, 0.8
    returns = lambda_returns(signal, after, terminated, terminated | truncated, gamma=gamma, lam=lam)

    def n_step(t, n, row):
        """n rewards and the value after them, or fewer where the episode is over sooner."""
        total = 0.0
        for k in range(n):
            total += gamma**k * signal[t + k, row]
            if terminated[t + k, row]:
                return total
            if truncated[t + k, row]:
                return total + gamma ** (k + 1) * after[t + k, row]
        return total + gamma**n * after[t + n - 1, row]

    for t in range(9):
        left = 9 - t
        for row in range(30):
            mixture = (1 - lam) * sum(lam ** (n - 1) * n_step(t, n, row) for n in range(1, left)) + lam ** (left - 1) * n_step(t, left, row)
            assert float(returns[t, row]) == pytest.approx(float(mixture), abs=1e-12)


def test_critic_learns_the_values_and_the_slopes_of_a_known_problem():
    """Values and, what the actor lives on, their derivatives, for a fixed feedback.

    The overall level of a critic that learns from itself drifts by 10 to 20 percent. But every episode is cut after 0.6 s, and the
    discount looks ahead 1 s: were the cut taken for the end, the level would be off by half.
    """
    gamma, gain = 0.98, np.array([0.5, 0.8, 0.0])
    env = LinearRocket(256, length=30, instability=4.0)
    learning = learner(ShacSpec(horizon=16, gamma=gamma, critic_lr=5e-3, critic_iterations=2, actor_lr=1e-12), env, iterations=10**6)     # nothing fades
    set_gain(learning.actor, gain)
    for i in range(80):
        metrics = learning.iterate(i)
    p, c = env.value(gain, gamma, noise=shac._NOISE)
    obs = learning.obs.detach().clone().requires_grad_(True)
    value = learning.target(obs)
    slopes = torch.autograd.grad(value.sum(), obs)[0].numpy()
    x = obs.detach().numpy()
    known = np.einsum("ni,ij,nj->n", x, p, x) + c
    assert np.corrcoef(value.detach(), known)[0, 1] > 0.98
    assert float(value.mean()) == pytest.approx(known.mean(), rel=0.3)
    for k, name in enumerate(("tilt", "rate", "nozzle")):
        assert np.corrcoef(slopes[:, k], 2 * (x @ p)[:, k])[0, 1] > 0.9, name
    assert metrics["critic_loss"] < 0.2


def test_it_finds_the_best_feedback_of_an_unstable_rocket():
    """Against the Riccati equation, starting without any feedback."""
    env = LinearRocket(128, instability=12.0)
    learning = learner(ShacSpec(horizon=16, actor_lr=0.15, critic_lr=5e-3, critic_iterations=1), env, iterations=60)
    for i in range(60):
        metrics = learning.iterate(i)
    assert env.mean_cost(gain_of(learning.actor), 0.99) < 1.04 * env.mean_cost(env.best_gain(0.99), 0.99)
    assert set(metrics) >= {"actor_loss", "critic_loss", "gradient_norm", "learning_rate", "value"}


# --- the critic ------------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", [
    PolicyNetSpec(hidden=[8, 8]), PolicyNetSpec(type="gru", hidden=[6]), PolicyNetSpec(type="gru", hidden=[7, 6]), LINEAR,
], ids=["mlp", "gru", "mlp-gru", "linear"])
def test_standardising_changes_the_numbers_but_not_the_function(policy):
    torch.manual_seed(0)
    actor, critic = ActorNet(policy, 4, 2).double(), Critic(4).double()
    obs, memory = 3.0 * torch.randn(50, 4, dtype=F64) + 2.0, torch.randn(50, actor.memory_size, dtype=F64)
    assert not critic(obs).any(), "a critic that has learned nothing says nothing"
    with critic.learning(obs, 100.0 * obs[:, 0]) as (x, y):
        assert 0.01 < critic(x).std() < 1.0, "of the size it will have to be"
    action, value = actor(obs, memory)[0], critic(obs)
    with critic.learning(5.0 * obs, 7.0 * value.detach() + 40.0), standardised(actor, critic.inputs):
        x = critic.inputs.standardise(obs)
        torch.testing.assert_close(actor(x, memory)[0], action)
        torch.testing.assert_close(critic(x), critic.outputs.standardise(value))
        assert not torch.allclose(critic(obs), value)
    torch.testing.assert_close(actor(obs, memory)[0], action)
    torch.testing.assert_close(critic(obs), value)


def test_moments_are_those_of_all_batches_at_first_and_follow_the_recent_ones_later():
    batches = [torch.randn(200, 2, dtype=F64) * scale + shift for scale, shift in ((1.0, 0.0), (3.0, 5.0), (0.1, -2.0))]
    moments = Moments(2, 1e-8).double()
    for batch in batches:
        moments.update(batch)
    torch.testing.assert_close(moments.mean, torch.cat(batches).mean(dim=0))
    torch.testing.assert_close(moments.std, torch.cat(batches).std(dim=0, correction=0))
    for _ in range(300):
        moments.update(batches[2])
    torch.testing.assert_close(moments.std, batches[2].std(dim=0, correction=0), rtol=1e-3, atol=0)
    constant = Moments(1, 0.01).double()
    constant.update(torch.ones(10, 1, dtype=F64))
    assert float(constant.standardise(torch.tensor([1.5], dtype=F64))) == pytest.approx(50.0), "a column that has never changed"
