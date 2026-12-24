"""Soft actor-critic: its memory, its arithmetic, and a problem whose best policy is known."""

import math

import numpy as np
import pytest
import torch
from known_problem import LinearRocket, gain_of, learner
from small_runs import make_env, training

from ember_sim.learn.algorithms import make_algorithm
from ember_sim.learn.algorithms.sac import Replay, Sac
from ember_sim.learn.env import StepResult
from ember_sim.learn.policy import ActorNet
from ember_sim.spec import AscentTask, PolicyNetSpec, SacSpec

descend = Sac._descend


def step(value: float, *, terminated: bool = False, truncated: bool = False) -> StepResult:
    """One rocket whose every number is ``value``."""
    v, flag = torch.tensor([value]), lambda b: torch.tensor([b])
    return StepResult(obs=v[:, None], reward=v, cost=-v, terminated=flag(terminated), truncated=flag(truncated), final_obs=v[:, None] + 0.5, success=flag(truncated), terms={})


def outlook(replay: Replay, start: float, ahead: int, gamma: float = 0.5) -> tuple[float, float, float]:
    """Rewards, last observation and discount for the moment whose observation was ``start``."""
    obs, _, rewards, after, discount, _ = replay.sample(500, ahead, gamma, torch.Generator().manual_seed(0))
    found = {(float(r), float(a), float(d)) for o, r, a, d in zip(obs[:, 0], rewards, after[:, 0], discount) if float(o) == start}
    assert len(found) == 1, f"every sample of one moment is the same, but got {found}"
    return found.pop()


def test_rewards_ahead_stop_at_the_end_of_an_episode():
    """Ten steps with the rewards 1, 2, 4, ...; the third ends in a loss, the seventh is cut."""
    replay = Replay(16, torch.zeros(1, 1), 1)
    for k in range(10):
        replay.add(torch.tensor([[float(k)]]), torch.zeros(1, 1), step(2.0**k, terminated=k == 2, truncated=k == 6))
    # With a discount of a half every later reward weighs as much as the first.
    assert outlook(replay, 0.0, 2) == (2.0, 2.5, 0.25)              # 1 + 2 / 2, then half of a half for what follows step 1
    assert outlook(replay, 1.0, 4) == (4.0, 4.5, 0.0)               # lost in the second step: nothing follows
    assert outlook(replay, 2.0, 4) == (4.0, 4.5, 0.0)
    assert outlook(replay, 5.0, 4) == (64.0, 64.5, 0.25)            # cut in the second step: worth what comes after its last state
    assert outlook(replay, 3.0, 4) == (32.0, 64.5, 0.0625)
    assert outlook(replay, 4.0, 1) == (16.0, 16.5, 0.5)


def test_old_steps_are_overwritten_and_never_mixed_with_new_ones():
    replay = Replay(4, torch.zeros(1, 1), 1)
    for k in range(11):
        replay.add(torch.tensor([[float(k)]]), torch.zeros(1, 1), step(float(k)))
        assert len(replay) == min(k + 1, 4)
    obs, _, rewards, after, _, following = replay.sample(200, 2, 1.0, torch.Generator().manual_seed(1))
    assert set(obs[:, 0].tolist()) == {7.0, 8.0, 9.0}, "a stretch that starts at 10 would run into step 7"
    torch.testing.assert_close(rewards, 2 * obs[:, 0] + 1)
    torch.testing.assert_close(after, obs + 1.5)
    torch.testing.assert_close(following, obs + 0.5)


@pytest.fixture(scope="module")
def env():
    return make_env(training(AscentTask(start="flight"), envs=4, policy=PolicyNetSpec(hidden=[8])))


def make_sac(env, actor: ActorNet | None = None, **changes) -> Sac:
    torch.manual_seed(0)
    spec = SacSpec(**{"batch": 32, "warmup": 0, "updates_per_step": 1, **changes})
    return make_algorithm(spec, env, actor or ActorNet(PolicyNetSpec(hidden=[8]), env.obs_dim, env.act_dim), iterations=10, generator=torch.Generator().manual_seed(1))


def test_density_of_random_actions_is_that_of_their_histogram():
    """The probability density the algorithm assigns to its actions, against counting them."""
    env = LinearRocket(1)
    sac, n = make_sac(env), 200_000
    with torch.no_grad():
        sac.spread.bias.fill_(-0.3)
        sac.actor.head.bias.fill_(0.4)
        action, log_density = sac._sample(torch.zeros(n, env.obs_dim))
    counts, edges = np.histogram(action[:, 0].numpy(), bins=40, range=(-0.9, 0.95))
    claimed = [float(log_density[(action[:, 0] > a) & (action[:, 0] <= b)].exp().mean()) for a, b in zip(edges, edges[1:])]
    np.testing.assert_allclose(claimed, counts / n / np.diff(edges), rtol=0.06)


@pytest.mark.parametrize("lost", [False, True])
def test_value_of_a_steady_flight_is_its_reward_per_second_and_a_loss_ends_it(lost, monkeypatch):
    """Reward 3 per second forever, in episodes that are cut after every fifth step, is worth 3 at each of the five. If
    the fifth step is a loss instead, they are worth what is still to come before it."""
    monkeypatch.setattr("ember_sim.learn.algorithms.sac._CRITIC", (32, 32))
    env = LinearRocket(1)
    sac = make_sac(env, gamma=0.9, tau=0.2, learning_rate=0.01, batch=64)
    sac.log_temperature.data.fill_(-30.0)       # randomness is worth nothing here
    seen = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0]])    # at each of the five steps
    replay, reward = Replay(50, seen[:1], 1), torch.tensor([3.0 * env.dt])
    for k in range(50):
        last = torch.tensor([k % 5 == 4])
        replay.add(seen[k % 5][None], torch.zeros(1, 1), StepResult(
            obs=seen[:1], reward=reward, cost=-reward, terminated=last & lost, truncated=last & (not lost), final_obs=seen[(k + 1) % 5][None], success=last, terms={}))
    for _ in range(300):
        sac._learn(*replay.sample(64, 3, 0.9, sac.generator))
    values = sac.critic(seen, torch.zeros(5, 1)).mean(dim=0).tolist()
    np.testing.assert_allclose(values, [3.0 * (1 - 0.9 ** (5 - k)) for k in range(5)] if lost else [3.0] * 5, atol=0.25)


def test_finds_a_policy_nearly_as_good_as_the_best():
    """On a linear rocket whose best feedback comes from a Riccati equation, starting from none."""
    env, gamma = LinearRocket(64), 0.97
    sac = learner(SacSpec(learning_rate=0.005, buffer=100_000, batch=128, gamma=gamma, tau=0.05, updates_per_step=1, warmup=1000), env)
    cost = lambda: env.mean_cost(gain_of(sac.actor), gamma)  # noqa: E731
    best = env.mean_cost(env.best_gain(gamma), gamma)
    assert cost() > 5.0 * best
    for i in range(4):
        metrics = sac.iterate(i)
    assert cost() < 1.25 * best         # 1.03 to 1.17 with other seeds
    assert metrics["success_rate"] == 1.0 and sac.env_steps == 4 * 64 * 64


def test_a_policy_is_taught_to_give_similar_answers_to_successive_observations(monkeypatch):
    """Whatever the critics say: here they are indifferent, and the observations jump back and forth."""
    monkeypatch.setattr(Sac, "_descend", lambda self, which, loss: descend(self, which, loss) if which == "actor" else None)
    sac = make_sac(LinearRocket(1), learning_rate=0.02)
    for p in sac.critic.parameters():
        p.data.zero_()
    sac.log_temperature.data.fill_(-30.0)
    with torch.no_grad():
        sac.actor.head.weight.mul_(100.0)
    here, there = torch.tensor([[1.0, 0.5, -1.0]]).repeat(32, 1), torch.tensor([[-1.0, 0.0, 1.0]]).repeat(32, 1)
    jump = lambda: (sac._mean(here) - sac._mean(there)).abs().max().item()  # noqa: E731
    before, nothing = jump(), torch.zeros(32)
    for _ in range(60):
        sac._learn(here, torch.zeros(32, 1), nothing, there, nothing, there)
    assert before > 0.1 and jump() < 0.1 * before


def test_starts_with_random_actions_and_only_then_learns(env, monkeypatch):
    monkeypatch.setattr("ember_sim.learn.algorithms.sac._STEPS", 32)
    sac = make_sac(env, warmup=4 * 40)
    before = [p.clone() for p in sac.actor.parameters()]
    assert "critic_loss" not in sac.iterate(0) and sac.updates == 0
    assert all(torch.equal(a, b) for a, b in zip(before, sac.actor.parameters()))
    actions = sac.replay.action[:32].flatten()
    assert actions.abs().max() > 0.95 and actions.std().item() == pytest.approx(1 / math.sqrt(3), rel=0.1), "evenly spread"
    metrics = sac.iterate(1)
    assert sac.updates == 24 and math.isfinite(metrics["critic_loss"]) and sac.env_steps == 2 * 32 * 4
    assert not torch.equal(before[0], next(iter(sac.actor.parameters())))


def test_a_saved_state_continues_the_same_way(tmp_path):
    env = LinearRocket(4)
    sac = make_sac(env)
    sac.iterate(0)
    torch.save({"actor": sac.actor.state_dict(), "algorithm": sac.state_dict()}, tmp_path / "state.pt")
    saved = torch.load(tmp_path / "state.pt", weights_only=True)
    twin = make_sac(env, ActorNet(sac.actor.spec, env.obs_dim, env.act_dim))
    twin.actor.load_state_dict(saved["actor"])
    twin.load_state_dict(saved["algorithm"])
    batch = sac.replay.sample(32, 4, 0.99, torch.Generator().manual_seed(5))
    for algorithm in (sac, twin):
        algorithm.generator.manual_seed(7)
    first, second = sac._learn(*batch), twin._learn(*batch)
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert all(torch.equal(a, b) for a, b in zip(sac.actor.parameters(), twin.actor.parameters()))
    assert twin.updates == sac.updates


def test_a_warmup_longer_than_the_memory_ends_when_that_is_full():
    sac = make_sac(LinearRocket(4), warmup=100_000, buffer=1000, batch=16)
    for i in range(5):
        sac.iterate(i)
    assert len(sac.replay) == 1000 and sac.updates == 5 * 64 - 250


def test_what_cannot_work_is_refused_with_a_way_out(env):
    with pytest.raises(ValueError, match="use policy.type 'mlp' with a policy.history"):
        make_sac(env, ActorNet(PolicyNetSpec(type="gru", hidden=[8]), env.obs_dim, env.act_dim))
    with pytest.raises(ValueError, match="algorithm.gamma has to be below 1"):
        make_sac(env, gamma=1.0)
