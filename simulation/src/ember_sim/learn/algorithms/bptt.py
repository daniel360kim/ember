"""Backpropagation through the simulator, also known as the analytic policy gradient.

The cost of a flight is a differentiable function of the weights of the policy, by way of every
sensor reading, command and physics step. Its gradient is exact and costs about as much as the flight,
whatever the number of weights, which is why this method needs few flights.

Its weakness is time. Unguided, the Atlas amplifies a small deviation ten thousand times during its burn,
and the gradient of a late cost with respect to an early action grows just as much, until it says more
about chance than about the policy. Two things keep this in check. With a ``horizon`` the gradient
reaches back only that many control steps, and the actor learns after each such window; for the attitude of
the Atlas a third of a second is enough. And :func:`tame` keeps the few rockets that are about to tumble from
drowning out the others. With whole episodes of an unstable linear rocket it made the difference between eight
and five out of eight runs that had learned to balance after six iterations.

What the gradient cannot see is an event: losing a rocket has a cost but no slope. The tilt that leads
there has one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from ...spec.training import BpttSpec
from ..env import StepResult
from .base import OnPolicy, descend, faded

_LOUDEST = 10.0     # times the median: what one rocket may contribute to the gradient of a step


def tame(gradient: Tensor) -> Tensor:
    """Backward hook for the actions (N, A) of one control step.

    Rows that are not finite, from rockets whose state has blown up, count as zero, and none counts more
    than ten times the median of those that count at all. This bounds what a rocket does to the weights of the
    policy. The gradient that runs on through the physics to earlier steps meets the next hook there.
    """
    size = gradient.norm(dim=-1, keepdim=True)
    counts = size.isfinite() & (size > 0.0)
    typical = torch.where(counts, size, torch.nan).nanmedian()
    return torch.where(counts, gradient * (_LOUDEST * typical / size).clamp(max=1.0), torch.zeros_like(gradient))


class Bptt(OnPolicy):
    """Follows the gradient of the mean cost of an episode, or of a window of ``horizon`` steps."""

    spec: BpttSpec

    def __init__(self, spec, env, actor, *, iterations, generator):
        super().__init__(spec, env, actor, iterations=iterations, generator=generator)
        self.optimizer = torch.optim.Adam(actor.parameters(), lr=spec.learning_rate)
        env.autoreset = spec.horizon is not None

    def iterate(self, i: int) -> dict[str, float]:
        rate = self.optimizer.param_groups[0]["lr"] = faded(self.spec.learning_rate, i, self.iterations)
        loss = self.window() if self.spec.horizon else self.episode()
        norm = descend(self.optimizer, loss, self.spec.grad_clip)
        self.detach()
        return {**self.episodes.metrics(), "loss": loss.item(), "gradient_norm": norm, "learning_rate": rate}

    def window(self) -> Tensor:
        """Fly on for ``horizon`` steps. Returns their cost per rocket."""
        if self.obs is None:
            self.launch()
        return sum(self._step().cost for _ in range(self.spec.horizon)).mean()

    def episode(self) -> Tensor:
        """Fly one episode with every rocket, from beginning to end. Returns the mean cost."""
        self.launch()
        flying, cost = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.env.device), 0.0
        while flying.any():
            step = self._step(flying)
            cost = cost + step.cost * flying
            flying = flying & ~(step.terminated | step.truncated)
        return cost.mean()

    def _step(self, taking_part: Tensor | None = None) -> StepResult:
        action, memory = self.actor(self.obs, self.memory)
        action.register_hook(tame)
        return self.fly(action, memory, taking_part)

    def state_dict(self) -> dict[str, Any]:
        return {"optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
