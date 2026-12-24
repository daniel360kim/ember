"""Evolution strategies: the search on functions with known minima, and candidates that share their flights."""

import math

import numpy as np
import pytest
import torch
from small_runs import make_env, training
from torch.nn.utils import parameters_to_vector

from ember_sim.learn.algorithms import make_algorithm
from ember_sim.learn.algorithms.es import AntitheticEs, CmaEs, share_episodes
from ember_sim.learn.policy import ActorNet
from ember_sim.spec import AscentTask, EsSpec, PolicyNetSpec

F64 = torch.float64
#: Episodes of which some end within a few steps
SHORT = AscentTask(start="flight", initial_tilt_deg=9.5, initial_rate_deg_s=120.0, max_tilt_deg=10.0)


def ellipsoid(x):
    """Six orders of magnitude between the curvatures along the axes, minimum at 1."""
    n = x.shape[-1]
    return (10.0 ** (6.0 * torch.arange(n, dtype=F64) / (n - 1)) * (x - 1.0) ** 2).sum(-1)


def rosenbrock(x):
    """A curved valley with its minimum at 1."""
    return (100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1.0 - x[:, :-1]) ** 2).sum(-1)


def evaluations(function, n: int, seed: int, target: float = 1e-10) -> int:
    search, count = CmaEs(torch.zeros(n, dtype=F64), 0.5, 4 + int(3 * math.log(n)), generator=torch.Generator().manual_seed(seed)), 0
    while function(search.mean[None])[0] > target and count < 20000:
        x = search.ask()
        search.tell(x, function(x))
        count += len(x)
    assert abs(search.mean - 1.0).max() < 1e-3
    return count


def test_covariance_adaptation_finds_known_minima():
    """And does not care which way the axes of a function point, which only an adapted covariance achieves."""
    rotation = torch.linalg.qr(torch.randn(6, 6, dtype=F64, generator=torch.Generator().manual_seed(3)))[0]
    turned = lambda x: ellipsoid((x - 1.0) @ rotation + 1.0)  # noqa: E731
    straight, oblique = (np.median([evaluations(f, 6, seed) for seed in range(3)]) for f in (ellipsoid, turned))
    assert straight < 4500 and oblique == pytest.approx(straight, rel=0.2)
    assert evaluations(rosenbrock, 6, 0) < 5000


def test_covariance_learns_the_inverse_of_the_curvature():
    """Of a quadratic function, up to a factor."""
    curvature = torch.tensor([[4.0, 1.5, 0.0], [1.5, 1.0, 0.2], [0.0, 0.2, 25.0]], dtype=F64)
    search = CmaEs(torch.ones(3, dtype=F64), 1.0, 12, generator=torch.Generator().manual_seed(0))
    shapes = []
    for i in range(150):
        x = search.ask()
        search.tell(x, ((x @ curvature) * x).sum(-1))
        shapes += [search.covariance / search.covariance.det() ** (1 / 3)] * (i >= 50)
    inverse = torch.linalg.inv(curvature)
    found = torch.linalg.eigvals(torch.stack(shapes).mean(0) @ curvature * inverse.det() ** (1 / 3)).real
    assert found.min() > 0.6 and found.max() < 1.7, f"one for all axes would be perfect: {found}"


def test_impossible_candidates_count_as_the_worst():
    search = CmaEs(torch.full((2,), 0.5, dtype=F64), 0.3, 8, generator=torch.Generator().manual_seed(0))
    for _ in range(40):
        x = search.ask()
        search.tell(x, torch.where(x[:, 0] > 0.2, (x**2).sum(-1), math.nan))        # the minimum lies beyond a cliff
    assert 0.2 < search.mean[0] < 0.25 and abs(search.mean[1]) < 0.05


def test_antithetic_estimate_follows_the_slope_and_shrugs_off_outliers():
    """On a tilted plane the ranks of the costs point down the slope, however large one of the costs is."""
    slope = torch.tensor([3.0, -1.0, 0.0, 0.5])
    search = AntitheticEs(torch.zeros(4), 0.1, 4000, learning_rate=0.1, generator=torch.Generator().manual_seed(0))
    x = search.ask()
    torch.testing.assert_close(x.mean(0), torch.zeros(4), atol=1e-6, rtol=0)
    costs = x @ slope
    costs[costs.argmax()] = 1e9
    search.tell(x, costs)
    gradient = search._mean.grad
    assert torch.cosine_similarity(gradient, slope, dim=0) > 0.995
    torch.testing.assert_close(search.mean, -0.1 * gradient.sign() * (gradient != 0), atol=1e-4, rtol=0)       # the first step of Adam


@pytest.mark.parametrize("make", [lambda g: CmaEs(torch.ones(5), 0.3, 6, generator=g), lambda g: AntitheticEs(torch.ones(5), 0.3, 6, learning_rate=0.1, generator=g)])
def test_a_saved_search_continues_the_same_way(make, tmp_path):
    first, second = make(torch.Generator().manual_seed(0)), make(torch.Generator().manual_seed(9))
    for _ in range(5):
        x = first.ask()
        first.tell(x, (x**2).sum(-1))
    torch.save(first.state_dict(), tmp_path / "search.pt")
    second.load_state_dict(torch.load(tmp_path / "search.pt", weights_only=True))
    for search in (first, second):
        search.generator.manual_seed(4)
        for _ in range(3):
            x = search.ask()
            search.tell(x, (x**2).sum(-1))
    torch.testing.assert_close(first.mean, second.mean, rtol=0, atol=0)


# --- flying ------------------------------------------------------------------------------------


def evolution(envs: int = 8, policy: PolicyNetSpec | None = None, **algorithm):
    spec = training(SHORT, envs=envs, estimator="noisy", policy=policy or PolicyNetSpec(type="linear"))
    env = make_env(spec)
    env.max_episode_steps = 8
    torch.manual_seed(0)
    actor = ActorNet(spec.policy, env.obs_dim, env.act_dim)
    return make_algorithm(EsSpec(**{"population": 4, "episodes": 2, **algorithm}), env, actor, iterations=5, generator=torch.Generator().manual_seed(1))


def test_all_candidates_fly_the_same_episodes():
    env = make_env(training(envs=6))
    env.reset()
    before = env.state.x.clone()
    share_episodes(env, 3)
    x, ep = env.state.x.unflatten(0, (3, 2)), env.state.ctx.ep.data.unflatten(0, (3, 2))
    assert torch.equal(x[0], before[:2]) and torch.equal(x[0], x[1]) and torch.equal(x[0], x[2]) and not torch.equal(x[0, 0], x[0, 1])
    assert torch.equal(ep[0], ep[2]) and not torch.equal(ep[0, 0], ep[0, 1]) and torch.equal(env.state.obs[:2], env.state.obs[4:])
    with pytest.raises(ValueError, match="flies 6 rockets, and this is the state of 2"):
        env.state = env.state.rows(slice(2))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("policy", [PolicyNetSpec(hidden=[5]), PolicyNetSpec(type="gru", hidden=[4, 3])], ids=lambda p: p.type)
def test_candidates_flown_together_do_what_each_would_do_alone(policy):
    """Costs of four different networks from one batch, against flying each of them in the ordinary way."""
    es = evolution(policy=policy)
    env, candidates = es.env, es.search.ask()
    env.loop.sensors.imu.rms.zero_(), env.loop.sensors.imu.rest_rms.zero_()    # sensor noise is not shared
    env.reset(torch.Generator().manual_seed(2))
    together = es.fly(candidates)
    env.reset(torch.Generator().manual_seed(2))
    env.reset()
    share_episodes(env, 4)
    start, alone = env.state, []
    for candidate in candidates:
        torch.nn.utils.vector_to_parameters(candidate.float(), es.actor.parameters())
        env.state, memory, flying = start, es.actor.initial_memory(8), torch.ones(8, dtype=torch.bool)
        cost = torch.zeros(8)
        with torch.no_grad():
            while flying.any():
                action, memory = es.actor(env.state.obs, memory)
                step = env.step(action)
                cost += step.cost * flying
                flying = flying & ~(step.terminated | step.truncated)
        alone.append(cost[:2].mean())
    np.testing.assert_allclose(together[:, 0], alone, rtol=1e-3)
    assert together[:, 0].std() > 1e-3 and es.env_steps > 0


@pytest.mark.parametrize("variant", ["cma", "openai"])
def test_an_iteration_moves_the_actor_from_where_it_is(variant):
    """Also if it has been given the weights of another policy since the algorithm was made."""
    es = evolution(variant=variant, sigma=0.01)
    with torch.no_grad():
        es.actor.head.weight += 5.0
    before = parameters_to_vector(es.actor.parameters()).detach().clone()
    metrics = es.iterate(0)
    after = parameters_to_vector(es.actor.parameters()).detach()
    assert not torch.equal(before, after) and (before - after).abs().max() < 0.05
    torch.testing.assert_close(after, es.search.mean.float())
    assert {"cost", "reward", "episode_length", "success_rate", "sigma"} <= metrics.keys() and metrics["cost"] > 0
    assert metrics["reward"] + metrics["cost"] == pytest.approx(metrics["episode_length"] * es.env.dt, rel=1e-3)
    assert es.env_steps == round(metrics["episode_length"] * 8)


def test_more_episodes_than_rockets_are_flown_in_rounds():
    assert evolution(episodes=5).rounds == 3 and evolution(episodes=1).rounds == 1


def test_settings_that_cannot_work_are_refused_with_a_way_out():
    with pytest.raises(ValueError, match="set num_envs to a multiple of the population, best 48"):
        evolution(population=6, episodes=8)
    with pytest.raises(ValueError, match="use the variant 'openai', or a smaller policy"):
        evolution(policy=PolicyNetSpec(hidden=[32, 32]))
    with pytest.raises(ValueError, match="has to be even, not 5"):
        AntitheticEs(torch.zeros(3), 0.1, 5, learning_rate=0.1)


@pytest.mark.slow
def test_evolves_a_linear_policy_that_flies():
    """From one that loses nearly every rocket. Without gradients, on nominal rockets that start in flight. After half as many generations it depends
    on the random start whether nine of ten rockets stay upright."""
    spec = training(AscentTask(start="flight", initial_tilt_deg=3.0), envs=128, estimator="noisy", policy=PolicyNetSpec(type="linear"))
    env = make_env(spec, compile=True)
    actor = ActorNet(spec.policy, env.obs_dim, env.act_dim)
    es = make_algorithm(EsSpec(population=16, episodes=8, sigma=0.3), env, actor, iterations=30, generator=torch.Generator().manual_seed(0))
    before = env.snapshot(actor, 64, seed=1)[0]
    for i in range(30):
        es.iterate(i)
    after = env.snapshot(actor, 64, seed=1)[0]
    assert before["success"] < 0.6 and after["success"] > 0.9 and after["cost"] < 0.5 * before["cost"], (before, after)
