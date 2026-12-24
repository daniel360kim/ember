"""Evolution strategies: policies are improved by trying out variations, without any gradient.

Each generation draws candidates around the present best guess, flies them all in one batch, and
moves the guess toward those that did well. Only the total reward of a flight counts, so nothing
about the simulator, the network or the cost has to be smooth.

*Common random numbers.* All candidates of a generation fly the same episodes: the same rockets,
starts and gusts. Otherwise the luck of the draw would decide more often than the policy, because
costs differ far more between two flights than between two similar policies. Only the noise of the
sensors is each rocket's own. It changes the cost of a flight some 20 times less than another episode would.

*Two variants.* :class:`CmaEs` learns the shape of the landscape and needs no tuning, but for n weights it
takes a matrix of n^2 numbers and tens of n^2 candidates to learn it. That suits linear policies and
networks of up to a few hundred weights. :class:`AntitheticEs` treats all directions alike and scales to any
size. Both are short enough to have here, which saves a dependency and keeps their state in the
checkpoint. :class:`CmaEs` also searches the gains in ``control.tune``.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import torch
from torch import Tensor
from torch.func import functional_call, vmap
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from ...spec.training import EsSpec
from ..env import RocketVecEnv
from .base import Algorithm

_LARGEST_COVARIANCE = 1000      # weights; beyond that 'cma' would take longer to learn its matrix than anyone waits
_DECAY = 0.03                   # reward that a mean squared weight of 1 costs


# --- searching ------------------------------------------------------------------------------------


class CmaEs:
    """Covariance matrix adaptation: finds the minimum of a function from the order of its values.

    ::

        search = CmaEs(start, sigma, population, generator=generator)
        for _ in range(generations):
            x = search.ask()                    # (population, n)
            search.tell(x, function(x))         # (population,), lower is better
        search.mean

    Candidates come from a normal distribution. Its mean moves to the better half of them, its
    covariance grows along the directions in which that succeeds, and its size ``sigma`` rises while
    successive moves agree and falls while they cancel. This is the (mu/mu_w, lambda) strategy with the
    default constants of N. Hansen, "The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772, without
    negative weights.
    """

    def __init__(self, mean: Tensor, sigma: float, population: int, *, generator: torch.Generator | None = None):
        self.mean, self.sigma, self.population, self.generator = mean.detach().cpu().double(), float(sigma), population, generator
        n, parents = len(mean), population // 2
        if parents < 2:
            raise ValueError(f"an evolution strategy needs at least 4 candidates, got {population}")
        weights = math.log((population + 1) / 2) - torch.arange(1, parents + 1, dtype=torch.float64).log()
        self.weights = weights / weights.sum()
        mass = 1.0 / float((self.weights**2).sum())     # of how many equal parents the weighted ones are worth
        self.step_rate = (mass + 2) / (n + mass + 5)
        self.damping = 1 + 2 * max(0.0, math.sqrt((mass - 1) / (n + 1)) - 1) + self.step_rate
        self.path_rate = (4 + mass / n) / (n + 4 + 2 * mass / n)
        self.one_rate = 2 / ((n + 1.3) ** 2 + mass)
        self.many_rate = min(1 - self.one_rate, 2 * (mass - 2 + 1 / mass) / ((n + 2) ** 2 + mass))
        self.mass, self.expected = mass, math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))    # length of a normal vector
        self.covariance = torch.eye(n, dtype=torch.float64)
        self.step_path = torch.zeros_like(self.mean)
        self.path = torch.zeros_like(self.mean)
        self.generation = 0
        self._decompose()

    def ask(self) -> Tensor:
        """(population, n) candidates."""
        device = self.generator.device if self.generator is not None else "cpu"
        z = torch.randn(self.population, len(self.mean), generator=self.generator, device=device).to(self.mean)
        return self.mean + self.sigma * (z * self._lengths) @ self._axes.T

    def tell(self, candidates: Tensor, costs: Tensor) -> None:
        """Learn from the ``costs`` (population,) of ``candidates``. Values that are not finite count as the worst."""
        order = torch.nan_to_num(costs.detach().cpu().double(), nan=math.inf).argsort(stable=True)
        steps = (candidates.to(self.mean)[order[: len(self.weights)]] - self.mean) / self.sigma
        move = self.weights @ steps
        self.mean = self.mean + self.sigma * move
        self.generation += 1

        rate, straight = self.step_rate, self._axes @ ((move @ self._axes) / self._lengths)
        self.step_path = (1 - rate) * self.step_path + math.sqrt(rate * (2 - rate) * self.mass) * straight
        length = float(self.step_path.norm()) / math.sqrt(1 - (1 - rate) ** (2 * self.generation))
        # While the steps are still growing fast, the covariance waits, or it would grow with them.
        settled = float(length < (1.4 + 2 / (len(self.mean) + 1)) * self.expected)
        rate = self.path_rate
        self.path = (1 - rate) * self.path + settled * math.sqrt(rate * (2 - rate) * self.mass) * move
        kept = 1 - self.one_rate - self.many_rate + (1 - settled) * self.one_rate * rate * (2 - rate)
        self.covariance = kept * self.covariance + self.one_rate * torch.outer(self.path, self.path) + self.many_rate * steps.T @ (self.weights[:, None] * steps)
        self.sigma *= math.exp(self.step_rate / self.damping * (float(self.step_path.norm()) / self.expected - 1))
        self._decompose()

    def _decompose(self) -> None:
        variances, self._axes = torch.linalg.eigh(0.5 * (self.covariance + self.covariance.T))
        self._lengths = variances.clamp_min(1e-20).sqrt()

    def state_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in ("mean", "sigma", "covariance", "step_path", "path", "generation")}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        vars(self).update(state)
        self._decompose()


class AntitheticEs:
    """Estimates the slope of the smoothed landscape from pairs of opposite steps, and follows it with Adam.

    Salimans et al., "Evolution Strategies as a Scalable Alternative to Reinforcement Learning",
    arXiv:1703.03864. Ranks stand in for the costs, so one lost rocket counts no more than any other
    last place. Use it like :class:`CmaEs`.
    """

    def __init__(self, mean: Tensor, sigma: float, population: int, *, learning_rate: float, generator: torch.Generator | None = None):
        if population % 2:
            raise ValueError(f"candidates come in pairs of opposite steps, so the population has to be even, not {population}")
        self.sigma, self.population, self.generator = float(sigma), population, generator
        self._mean = mean.detach().clone().requires_grad_(True)
        self.optimizer = torch.optim.Adam([self._mean], lr=learning_rate)

    @property
    def mean(self) -> Tensor:
        return self._mean.detach()

    @mean.setter
    def mean(self, value: Tensor) -> None:
        self._mean.data.copy_(value)

    def ask(self) -> Tensor:
        z = torch.randn(self.population // 2, len(self.mean), generator=self.generator, device=self.mean.device, dtype=self.mean.dtype)
        return self.mean + self.sigma * torch.cat([z, -z])

    def tell(self, candidates: Tensor, costs: Tensor) -> None:
        ranks = torch.nan_to_num(costs.detach(), nan=math.inf).argsort().argsort().to(self.mean.dtype) / (self.population - 1) - 0.5
        self._mean.grad = ranks @ (candidates - self.mean) / (self.population * self.sigma**2)
        self.optimizer.step()

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._mean.data.copy_(state["mean"])
        self.optimizer.load_state_dict(state["optimizer"])


# --- flying candidates ------------------------------------------------------------------------------


def share_episodes(env: RocketVecEnv, candidates: int) -> None:
    """Let every candidate, one of so many equal parts of the batch, fly the episodes that the first part has just begun."""
    part = torch.arange(env.num_envs // candidates, device=env.device)
    vars(env.state).update(vars(env.state.rows(part.repeat(candidates))))


class EvolutionStrategy(Algorithm):
    """The actor is the mean of the search. That is a better policy than the best candidate, which was partly lucky."""

    spec: EsSpec

    def __init__(self, spec, env, actor, *, iterations, generator):
        super().__init__(spec, env, actor, iterations=iterations, generator=generator)
        if env.num_envs % spec.population:
            raise ValueError(f"{spec.population} candidates cannot share {env.num_envs} rockets evenly; "
                             f"set num_envs to a multiple of the population, best {spec.population * spec.episodes}, which flies all episodes at once")
        self.rounds = math.ceil(spec.episodes * spec.population / env.num_envs)
        env.autoreset = False
        start = parameters_to_vector(actor.parameters()).detach()
        if spec.variant == "openai":
            self.search = AntitheticEs(start, spec.sigma, spec.population, learning_rate=spec.learning_rate, generator=generator)
        elif len(start) <= _LARGEST_COVARIANCE:
            self.search = CmaEs(start, spec.sigma, spec.population, generator=generator)
        else:
            raise ValueError(f"the variant 'cma' adapts a matrix of {len(start)} by {len(start)} numbers for the {len(start)} weights of this policy; "
                             "use the variant 'openai', or a smaller policy such as type 'linear'")
        self._shapes = {name: p.shape for name, p in actor.named_parameters()}

    def iterate(self, i: int) -> dict[str, float]:
        self.search.mean = parameters_to_vector(self.actor.parameters()).detach().to(self.search.mean)      # wherever it comes from
        candidates = self.search.ask()
        cost, reward, steps, success = self.fly(candidates).unbind(-1)
        # Once a policy only knows full deflection, larger weights change nothing any more and would drift off.
        self.search.tell(candidates, _DECAY * candidates.square().mean(dim=-1).to(reward) - reward)
        vector_to_parameters(self.search.mean.to(self.env.device, self.env.dtype, copy=True), self.actor.parameters())
        return {
            "cost": cost.mean().item(), "reward": reward.mean().item(), "episode_length": steps.mean().item(), "success_rate": success.mean().item(),
            "best_reward": reward.max().item(), "sigma": self.search.sigma,
        }

    def fly(self, candidates: Tensor) -> Tensor:
        """Cost, reward, length in steps and success (population, 4), averaged over new episodes that all candidates share."""
        with warnings.catch_warnings():
            # Torch runs the candidates' recurrent layers one after the other and says so. Next to the physics it hardly shows.
            warnings.filterwarnings("ignore", message=".*batching rule for aten::gru_cell")
            return sum(self._round(candidates) for _ in range(self.rounds)) / self.rounds

    @torch.no_grad()
    def _round(self, candidates: Tensor) -> Tensor:
        env, groups = self.env, (len(candidates), -1)
        weights = self._weights(candidates)
        act = vmap(lambda own, obs, memory: functional_call(self.actor, own, (obs, memory)))
        env.reset()
        share_episodes(env, len(candidates))
        obs, memory = env.state.obs, self.actor.initial_memory(env.num_envs, device=env.device, dtype=env.dtype)
        totals, flying = torch.zeros(env.num_envs, 4, device=env.device, dtype=env.dtype), torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        while flying.any():
            action, memory = (v.flatten(0, 1) for v in act(weights, obs.unflatten(0, groups), memory.unflatten(0, groups)))
            step = env.step(action)
            obs = step.obs
            totals += flying[:, None] * torch.stack([step.cost, step.reward, torch.ones_like(step.cost), step.success.to(env.dtype)], dim=-1)
            flying = flying & ~(step.terminated | step.truncated)
        self.env_steps += int(totals[:, 2].sum())
        return totals.unflatten(0, groups).mean(dim=1)

    def _weights(self, candidates: Tensor) -> dict[str, Tensor]:
        """The candidates (population, n) as the named weights of the actor, each with the population in front."""
        parts = candidates.to(self.env.device, self.env.dtype).split([shape.numel() for shape in self._shapes.values()], dim=-1)
        return {name: part.unflatten(-1, shape) for (name, shape), part in zip(self._shapes.items(), parts)}

    def state_dict(self) -> dict[str, Any]:
        return {"search": self.search.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.search.load_state_dict(state["search"])
