"""Proximal policy optimisation: the distribution it explores with, how it judges what it tried, and what it learns."""

import math

import numpy as np
import pytest
import torch
from known_problem import LINEAR, LinearRocket, gain_of, learner, set_gain
from small_runs import F64
from torch.distributions import Independent, Normal, TransformedDistribution, kl_divergence
from torch.distributions.transforms import TanhTransform

from ember_sim.learn.algorithms.ppo import SquashedGaussian
from ember_sim.spec import PolicyNetSpec, PpoSpec


def normal(mean, log_std):
    return Independent(Normal(mean, log_std.exp()), 1)


def test_probabilities_are_those_of_the_squashed_action():
    generator = torch.Generator().manual_seed(0)
    mean, log_std = torch.randn(200, 2, generator=generator, dtype=F64), torch.tensor([-1.0, 0.3], dtype=F64)
    ours, latent = SquashedGaussian(mean, log_std), mean + log_std.exp() * torch.randn(200, 2, generator=generator, dtype=F64)
    reference = TransformedDistribution(normal(mean, log_std), TanhTransform(cache_size=1))
    torch.testing.assert_close(ours.log_prob(latent), reference.log_prob(reference.transforms[0](latent)))
    assert torch.isfinite(ours.log_prob(latent + 300.0)).all(), "also where tanh is 1 to machine precision"
    # The density of the action integrates to one.
    one = SquashedGaussian(torch.tensor([0.4], dtype=F64), torch.tensor([-0.5], dtype=F64))
    action = torch.linspace(-1.0, 1.0, 20001, dtype=F64)[1:-1]
    assert float(torch.trapezoid(one.log_prob(action.atanh().unsqueeze(-1)).exp(), action)) == pytest.approx(1.0, abs=1e-6)


def test_divergence_and_entropy():
    mean, log_std = torch.tensor([[0.3, -1.0]], dtype=F64), torch.tensor([-0.4, 0.2], dtype=F64)
    now, before = SquashedGaussian(mean, log_std), SquashedGaussian(mean + 0.2, log_std - 0.3)
    torch.testing.assert_close(now.divergence_from(before), kl_divergence(normal(before.mean, before.log_std), normal(now.mean, now.log_std)))
    assert float(now.divergence_from(now)) == 0.0
    noise = torch.randn(400_000, 2, generator=torch.Generator().manual_seed(0), dtype=F64)
    measured = -now.log_prob(mean + log_std.exp() * noise).mean()
    assert float(now.entropy(noise).mean()) == pytest.approx(float(measured), abs=0.01)
    wide = [float(SquashedGaussian(torch.zeros(1, 1, dtype=F64), torch.tensor([s], dtype=F64)).entropy(noise[:, :1]).mean()) for s in (-2.0, 0.0, 3.0)]
    assert wide[1] > max(wide[0], wide[2]), "pressing everything against the limits is not more random"
    assert wide[1] < math.log(2.0), "of the uniform distribution"


def test_critic_takes_a_time_out_for_a_time_out():
    """Values under a fixed feedback against the known ones, although every episode is cut after 0.6 s, a third of the time the discount looks ahead."""
    gamma, gain, std = 0.98, np.array([0.5, 0.8, 0.0]), 0.2
    env = LinearRocket(256, length=30, instability=4.0)
    ppo = learner(PpoSpec(horizon=16, gamma=gamma, learning_rate=1e-12, target_kl=None, initial_std=std, epochs=2), env)
    set_gain(ppo.actor, gain)
    for i in range(80):
        metrics = ppo.iterate(i)
    p, c = env.value(gain, gamma, noise=std)
    x = ppo.obs.numpy()
    worth = env.dt / (1.0 - gamma) - np.einsum("ni,ij,nj->n", x, p, x) - c      # being alive is rewarded, cost is not
    value = ppo.critic(ppo.obs).detach().numpy()
    assert value.mean() == pytest.approx(worth.mean(), rel=0.1)
    assert np.corrcoef(value, worth)[0, 1] > 0.98
    assert metrics["critic_loss"] < 0.3 and metrics["kl"] < 1e-9


@pytest.mark.parametrize("policy", [LINEAR, PolicyNetSpec(type="gru", hidden=[8]), PolicyNetSpec(hidden=[8], activation="relu")], ids=["linear", "gru", "mlp"])
def test_learning_starts_from_what_was_flown(policy):
    """The network, shown the window again, repeats what it did, also from one episode to the next and with standardised observations."""
    env = LinearRocket(20, length=7, dtype=F64)
    ppo = learner(PpoSpec(horizon=16, epochs=1, minibatches=1), env, policy)
    ppo.iterate(0)      # so that the statistics are not trivial, and flights are in progress
    flown = ppo.window()
    assert flown.over.any()
    torch.testing.assert_close(ppo._means(flown), flown.mean, rtol=1e-9, atol=1e-12)
    data = flown if ppo.actor.cell is not None else flown.single_steps()
    assert data.obs.shape[1] == (20 if ppo.actor.cell is not None else 20 * 16)
    torch.testing.assert_close(ppo._means(data).flatten(), flown.mean.flatten(), rtol=1e-9, atol=1e-12)
    figures = ppo.learn(flown)
    assert figures["kl"] < 1e-20 and abs(figures["actor_loss"]) < 1e-9, "before the first step the ratio is one"


def test_an_action_that_has_become_very_likely_does_no_harm():
    """The probability of what was flown may grow by more than a floating-point number can hold."""
    env = LinearRocket(8)
    ppo = learner(PpoSpec(horizon=4, epochs=1, minibatches=1), env)
    for i in range(6):
        ppo.iterate(i)
    flown = ppo.window()
    flown.latent = flown.mean + 0.01
    flown.mean = flown.mean + 100.0         # it was next to impossible for the policy that flew
    assert math.isfinite(ppo.learn(flown)["gradient_norm"]) and torch.isfinite(ppo.actor.head.weight).all()


def test_the_actor_waits_for_the_critic_and_then_moves_as_far_as_wanted():
    env = LinearRocket(128, length=30, limit=0.5, instability=4.0)
    ppo = learner(PpoSpec(horizon=16, target_kl=0.02, learning_rate=1e-3, minibatches=4, epochs=4), env)
    before, moved = ppo.actor.head.weight.clone(), []
    for i in range(30):
        metrics = ppo.iterate(i)
        if i < 5:
            torch.testing.assert_close(ppo.actor.head.weight, before)
        moved.append(metrics["kl"])
    assert max(moved[:5]) < 1e-6
    assert 0.25 * 0.02 < np.mean(moved[10:]) < 4 * 0.02
    assert metrics["learning_rate"] != 1e-3


def test_it_learns_to_balance_an_unstable_rocket():
    """From nothing to feedback of the right signs, whose cost is close to the best there is."""
    env = LinearRocket(64, length=60, limit=0.8, instability=12.0)
    ppo = learner(PpoSpec(horizon=32, learning_rate=3e-3), env, iterations=40)
    for i in range(40):
        metrics = ppo.iterate(i)
    gain, best = gain_of(ppo.actor), env.best_gain(0.99)
    assert metrics["success_rate"] == 1.0 and ppo.env_steps == 40 * 32 * 64
    assert (gain[:2] > 0.3 * best[:2]).all()
    assert env.mean_cost(gain, 0.99) < 1.4 * env.mean_cost(best, 0.99)
