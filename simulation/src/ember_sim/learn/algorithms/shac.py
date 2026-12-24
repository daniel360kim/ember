"""Short-horizon actor-critic: exact gradients over a short window, and a learned value for everything after it.

Xu et al. 2022, "Accelerated Policy Learning with Parallel Differentiable Simulation". Like
``bptt`` with a horizon, but the window ends with the value of the state it leads to, as a critic
estimates it. So the actor also learns from what happens later, including events without a slope such as
the loss of a rocket.

The critic learns TD(lambda) returns of the same window. Those and the value at the end of the window
come from a smoothed copy of it, the target critic.

What the actor uses of the critic is its slope, and a critic can fit the values well and still slope the
wrong way. Two things keep that in bounds:

*Exploration.* A random share of every action shows the critic what an action does by itself. Without any, the
last action, which policies commonly observe, is a function of the other observations. The critic can then
ascribe the value to either; its slope along the last action came out a hundred times too steep, and nothing was
learned. The paper learns the size of the noise, here it fades in the course of the run.

*A head start.* The actor first follows the cost of the window alone, until the critic has seen a few.

The slopes remain the weak spot. At the end of the preset for the Atlas their direction was half right (a cosine of
0.5 with the gradient of what really followed), and hardly right at all for rockets that flew calmly (0.1): their
small values are drowned by those of the few that are about to be lost. Plain ``bptt`` with the same window ends up a
little better on that task.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import Tensor

from ...spec.training import ShacSpec
from .base import OnPolicy, descend, faded
from .bptt import tame
from .critic import Critic, lambda_returns

_NOISE = 0.3        # standard deviation of the exploration before squashing, in the first iteration
_START = 8          # windows the critic learns from before the actor listens to it
_MINIBATCHES = 4    # of each pass over a window when the critic learns


class Shac(OnPolicy):
    spec: ShacSpec

    def __init__(self, spec, env, actor, *, iterations, generator):
        super().__init__(spec, env, actor, iterations=iterations, generator=generator)
        self.critic = Critic(env.obs_dim).to(env.device, env.dtype)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=spec.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=spec.critic_lr)
        self._parts = {"critic": self.critic, "target": self.target, "actor_optimizer": self.actor_optimizer, "critic_optimizer": self.critic_optimizer}

    def iterate(self, i: int) -> dict[str, float]:
        rate = self.actor_optimizer.param_groups[0]["lr"] = faded(self.spec.actor_lr, i, self.iterations)
        self.critic_optimizer.param_groups[0]["lr"] = faded(self.spec.critic_lr, i, self.iterations)
        loss, obs, returns = self.window(faded(_NOISE, i, self.iterations))
        norm = descend(self.actor_optimizer, loss, self.spec.grad_clip)
        self.detach()
        error = self.learn_values(obs, returns)
        return {
            **self.episodes.metrics(), "actor_loss": loss.item(), "critic_loss": error, "value": returns.mean().item(),
            "gradient_norm": norm, "learning_rate": rate,
        }

    def window(self, noise: float) -> tuple[Tensor, Tensor, Tensor]:
        """Fly the next window, exploring with a standard deviation of ``noise``.

        Returns:
            Discounted cost per rocket with a graph; the observations (n, obs_dim) on the way; and what followed each
            of them (n,), as a target for the critic.
        """
        if self.obs is None:
            self.launch()
        seen, steps = [], []
        for _ in range(self.spec.horizon):
            seen.append(self.obs.detach())
            latent, memory = self.actor.latent(self.obs, self.memory)
            action = torch.tanh(latent + noise * torch.randn(latent.shape, generator=self.generator, device=latent.device, dtype=latent.dtype))
            action.register_hook(tame)
            steps.append(self.fly(action, memory))
        cost, after, terminated, truncated = (torch.stack([getattr(s, name) for s in steps]) for name in ("cost", "final_obs", "terminated", "truncated"))
        over, value = terminated | truncated, self.target(after)
        ahead = lambda lam, *signals: lambda_returns(*signals, terminated, over, gamma=self.spec.gamma, lam=lam)  # noqa: E731
        # With lambda = 1 only the value at the end of the window or of an episode counts. An episode that begins within the window
        # is a sum of its own, or the discount would make light of it.
        total = ahead(1.0, cost, value if self.critic.outputs.batches >= _START else torch.zeros_like(value))
        loss = (total[0] + (over[:-1] * total[1:]).sum(dim=0)).mean()
        with torch.no_grad():
            returns = ahead(self.spec.lam, cost, value)
        return loss, torch.stack(seen).flatten(0, 1), returns.flatten()

    def learn_values(self, obs: Tensor, returns: Tensor) -> float:
        """Fit the critic. Returns its mean squared error as a share of the variance of ``returns``."""
        spec, critic, errors = self.spec, self.critic, []
        smoothing = spec.target_smoothing if critic.outputs.batches > 0 else 0.0
        with critic.learning(obs, returns) as (x, y):
            for _ in range(spec.critic_iterations):
                for rows in torch.randperm(len(x), generator=self.generator, device=x.device).chunk(_MINIBATCHES):
                    loss = (critic(x[rows]) - y[rows]).square().mean()
                    descend(self.critic_optimizer, loss, spec.grad_clip)
                    errors.append(loss.detach())
        with torch.no_grad():
            for smooth, new in zip(self.target.parameters(), critic.parameters()):
                smooth.lerp_(new, 1.0 - smoothing)
        for own, new in zip(self.target.buffers(), critic.buffers()):
            own.copy_(new)
        return torch.stack(errors).mean().item()

    def state_dict(self) -> dict[str, Any]:
        return {name: part.state_dict() for name, part in self._parts.items()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name, part in self._parts.items():
            part.load_state_dict(state[name])
