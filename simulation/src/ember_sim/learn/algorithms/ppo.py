"""Proximal policy optimisation: reinforcement learning that treats the simulator as a black box.

Schulman et al. 2017, "Proximal Policy Optimization Algorithms". The policy tries random variations of
its commands, a critic tells which turned out better than expected, and the policy shifts toward
those, a little per iteration. It needs several times as many flights as the methods that
differentiate the simulator, but would work the same with an event, a table or a real rocket in the loop.

What it takes to work well:

*A good critic.* One command at 100 Hz changes the outlook of a rocket far less than the critic is
off by at first, so the quality of the critic decides how fast the policy learns. It gets standardised
numbers (see ``critic``), a large step size of its own, and a few iterations' start, during which the actor waits.
Otherwise the first steps would go anywhere, and ruin a policy that was good already.

*Time-outs are no failures.* A flight that is cut at burnout goes on as far as the policy can tell, so
its last state counts with its value. Only after a loss nothing follows.

*Step size by result.* After each minibatch the step size of the actor is raised or lowered to keep the
divergence between the policy that flew and the one that learns near ``target_kl``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from ...spec.training import PpoSpec
from .base import OnPolicy, descend, faded
from .critic import Critic, lambda_returns, standardised

_CRITIC_STEP = 8e-3         # Adam step size of the critic
_START = 5                  # iterations it is ahead of the actor
_STEPS = (1e-5, 3e-2)       # limits for that of the actor
_CHANGE = 1.5               # factor by which it is adapted
_UNLIKELY = 10.0            # largest logarithm of a probability ratio; an infinite one would have an undefined gradient
_HALF_LOG_TAU = 0.5 * math.log(2.0 * math.pi)


class SquashedGaussian:
    """Random actions: ``tanh`` of a normally distributed latent, (..., A) with independent components."""

    def __init__(self, mean: Tensor, log_std: Tensor):
        self.mean, self.log_std = mean, log_std

    def log_prob(self, latent: Tensor) -> Tensor:
        """Log density (...) of the action ``tanh(latent)``, as a density over actions."""
        away = (latent - self.mean) * (-self.log_std).exp()
        return -(0.5 * away**2 + self.log_std + _HALF_LOG_TAU + log_slope(latent)).sum(dim=-1)

    def entropy(self, noise: Tensor) -> Tensor:
        """Entropy (...) of the action, estimated with standard normal ``noise``: it has no closed form.

        Unlike that of the latent it has a maximum. Beyond it, more noise only presses more actions against their limits.
        """
        return (0.5 + self.log_std + _HALF_LOG_TAU + log_slope(self.mean + self.log_std.exp() * noise)).sum(dim=-1)

    def divergence_from(self, other: "SquashedGaussian") -> Tensor:
        """Kullback-Leibler divergence KL(other || self), (...). Squashing both alike does not change it."""
        ratio = other.log_std - self.log_std
        shift = (other.mean - self.mean) * (-self.log_std).exp()
        return (0.5 * ((2.0 * ratio).exp() + shift**2 - 1.0) - ratio).sum(dim=-1)


def log_slope(latent: Tensor) -> Tensor:
    """log(1 - tanh(latent)^2), precise also where tanh saturates."""
    return 2.0 * (math.log(2.0) - latent - softplus(-2.0 * latent))


@dataclass
class Experience:
    """A window of flight: (T, N, ...) for T steps of N rockets."""

    obs: Tensor
    mean: Tensor            # of the latent action
    latent: Tensor          # what was drawn
    over: Tensor            # (T, N) bool, an episode ended with this step
    advantage: Tensor       # (T, N) how much better than expected the step turned out, standardised
    returns: Tensor         # (T, N) discounted reward from the step on
    memory: Tensor          # (N, m) state of a recurrent actor at the first step

    def single_steps(self) -> "Experience":
        """The same as T * N sequences of one step, for actors without memory. Minibatches of those are less alike."""
        cut = {f.name: getattr(self, f.name).flatten(0, 1).unsqueeze(0) for f in fields(self) if f.name != "memory"}
        return Experience(**cut, memory=self.memory.repeat(len(self.obs), 1))

    def rows(self, index: Tensor) -> "Experience":
        return Experience(**{f.name: getattr(self, f.name)[index] if f.name == "memory" else getattr(self, f.name)[:, index] for f in fields(self)})


class Ppo(OnPolicy):
    """``learning_rate`` is where the step size of the actor starts, or, without a ``target_kl``, where it stays."""

    spec: PpoSpec

    def __init__(self, spec, env, actor, *, iterations, generator):
        super().__init__(spec, env, actor, iterations=iterations, generator=generator)
        like = dict(device=env.device, dtype=env.dtype)
        self.critic = Critic(env.obs_dim).to(**like)
        self.log_std = nn.Parameter(torch.full((env.act_dim,), math.log(spec.initial_std), **like))
        self.optimizer = torch.optim.Adam([
            {"params": [*actor.parameters(), self.log_std], "lr": spec.learning_rate},
            {"params": [*self.critic.parameters()], "lr": _CRITIC_STEP},
        ])

    def iterate(self, i: int) -> dict[str, float]:
        self.optimizer.param_groups[1]["lr"] = faded(_CRITIC_STEP, i, self.iterations)
        flown = self.window()
        figures = self.learn(flown)
        return {
            **self.episodes.metrics(), **figures, "value": flown.returns.mean().item(), "std": self.log_std.detach().exp().mean().item(),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }

    @torch.no_grad()
    def window(self) -> Experience:
        """Fly ``horizon`` steps with exploration and judge them."""
        if self.obs is None:
            self.launch()
        memory, std, seen, means, latents, steps = self.memory, self.log_std.exp(), [], [], [], []
        for _ in range(self.spec.horizon):
            seen.append(self.obs)
            mean, after = self.actor.latent(self.obs, self.memory)
            latent = mean + std * self._noise(mean)
            means.append(mean)
            latents.append(latent)
            steps.append(self.fly(torch.tanh(latent), after))
        reward, final, terminated, truncated = (torch.stack([getattr(s, name) for s in steps]) for name in ("reward", "final_obs", "terminated", "truncated"))
        obs, over = torch.stack(seen), terminated | truncated
        returns = lambda_returns(reward, self.critic(final), terminated, over, gamma=self.spec.gamma, lam=self.spec.lam)
        advantage = returns - self.critic(obs)
        advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-8)
        return Experience(obs, torch.stack(means), torch.stack(latents), over, advantage, returns, memory)

    def learn(self, flown: Experience) -> dict[str, float]:
        """Improve actor and critic with a window of experience."""
        log_std, figures = self.log_std.detach().clone(), []
        with self.critic.learning(flown.obs, flown.returns) as (obs, returns), standardised(self.actor, self.critic.inputs):
            data = replace(flown, obs=obs, returns=returns)
            if self.actor.cell is None:
                data = data.single_steps()
            for _ in range(self.spec.epochs):
                for rows in torch.randperm(data.obs.shape[1], generator=self.generator, device=obs.device).chunk(self.spec.minibatches):
                    figures.append(self._improve(data.rows(rows), log_std))
        actor, critic, norm, moved = zip(*figures)
        mean = lambda values: sum(values) / len(values)  # noqa: E731
        return {"actor_loss": mean(actor), "critic_loss": mean(critic), "gradient_norm": mean(norm), "kl": moved[-1]}

    def _improve(self, data: Experience, log_std: Tensor) -> tuple[float, float, float, float]:
        """One step on a minibatch, whose observations and returns are standardised.

        Args:
            log_std: that of the policy which flew.

        Returns:
            Loss of the actor, loss of the critic, norm of the gradient, and how far the policy had moved before this step.
        """
        spec = self.spec
        before, now = SquashedGaussian(data.mean, log_std), SquashedGaussian(self._means(data), self.log_std)
        ratio = (now.log_prob(data.latent) - before.log_prob(data.latent)).clamp(max=_UNLIKELY).exp()
        gain = torch.minimum(ratio * data.advantage, ratio.clamp(1.0 - spec.clip, 1.0 + spec.clip) * data.advantage).mean()
        error = (self.critic(data.obs) - data.returns).square().mean()
        loss, waiting = spec.value_coef * error, self.critic.outputs.batches <= _START
        if not waiting:
            loss = loss - gain
            if spec.entropy:
                loss = loss - spec.entropy * now.entropy(self._noise(now.mean)).mean()
        norm = descend(self.optimizer, loss, spec.grad_clip)
        moved = now.divergence_from(before).mean().item()
        if spec.target_kl is not None and not waiting:
            self._adapt(moved / spec.target_kl)
        return -gain.item(), error.item(), norm, moved

    def _means(self, data: Experience) -> Tensor:
        """What the present actor would have done, step after step where it has a memory."""
        if self.actor.cell is None:
            return self.actor.latent(data.obs, data.memory)[0]
        means, memory = [], data.memory
        for obs, over in zip(data.obs, data.over):
            mean, memory = self.actor.latent(obs, memory)
            memory = memory * ~over.unsqueeze(-1)
            means.append(mean)
        return torch.stack(means)

    def _adapt(self, excess: float) -> None:
        """Change the step size of the actor when the policy has moved twice or half as far as wanted."""
        group, (least, most) = self.optimizer.param_groups[0], _STEPS
        if excess > 2.0:
            group["lr"] = max(least, group["lr"] / _CHANGE)
        elif excess < 0.5:
            group["lr"] = min(most, group["lr"] * _CHANGE)

    def _noise(self, like: Tensor) -> Tensor:
        return torch.randn(like.shape, generator=self.generator, device=like.device, dtype=like.dtype)

    def state_dict(self) -> dict[str, Any]:
        return {"critic": self.critic.state_dict(), "log_std": self.log_std.detach(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.critic.load_state_dict(state["critic"])
        self.log_std.data.copy_(state["log_std"])
        self.optimizer.load_state_dict(state["optimizer"])
