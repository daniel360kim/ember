"""What every training algorithm has in common.

::

    algorithm = make_algorithm(spec.algorithm, env, actor, iterations=spec.iterations, generator=generator)
    for i in range(spec.iterations):
        metrics = algorithm.iterate(i)

An algorithm owns the training side of a run: how rockets are flown to gather experience, and how the
actor changes because of it. Budget, evaluation, checkpoints and curriculum are the business of
``learn.train``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import Tensor

from ...spec.base import Spec
from ..env import RocketVecEnv, StepResult
from ..policy import ActorNet

_LAST_STEP = 0.1        # share of a fading step size that is left in the last iteration


class Algorithm(ABC):
    """One way of improving a policy.

    Args:
        spec: the section ``algorithm`` of a :class:`~ember_sim.spec.training.TrainingSpec`.
        env: the rockets to learn from. The algorithm resets and steps it as it likes.
        actor: the network to train, in place.
        iterations: how many iterations are planned, for schedules that end with the run.
        generator: source of all randomness of the algorithm, on the device of ``env``.

    Attributes:
        env_steps: rocket control steps consumed so far.
    """

    env_steps: int

    def __init__(self, spec: Spec, env: RocketVecEnv, actor: ActorNet, *, iterations: int, generator: torch.Generator):
        self.spec, self.env, self.actor = spec, env, actor
        self.iterations, self.generator = iterations, generator
        self.env_steps = 0

    @abstractmethod
    def iterate(self, i: int) -> dict[str, float]:
        """Run training iteration ``i``, counted from zero, and return its metrics.

        Every algorithm reports ``cost``, ``reward``, ``episode_length`` and ``success_rate`` as
        :class:`EpisodeStatistics` defines them; losses, gradient norm and step size as they apply.

        Raises:
            FloatingPointError: numbers have become infinite or NaN and training cannot go on.
        """

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Everything besides the weights of the actor that a resumed run needs: optimisers, critics, normalisers."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Continue from what :meth:`state_dict` returned."""


class OnPolicy(Algorithm):
    """An algorithm that learns from what the present policy does, one window of control steps at a time.

    The rockets fly on from one window to the next. Only :meth:`launch` starts them all over.

    Attributes:
        obs: (N, obs_dim) what the rockets observe now; None before the first launch.
        memory: (N, m) state of a recurrent actor.
    """

    def __init__(self, spec: Spec, env: RocketVecEnv, actor: ActorNet, *, iterations: int, generator: torch.Generator):
        super().__init__(spec, env, actor, iterations=iterations, generator=generator)
        self.episodes = EpisodeStatistics(env)
        self.obs: Tensor | None = None
        self.memory: Tensor | None = None

    def launch(self) -> None:
        env = self.env
        self.obs, self.memory = env.reset(), self.actor.initial_memory(env.num_envs, device=env.device, dtype=env.dtype)
        self.episodes.forget_flights()

    def fly(self, action: Tensor, memory: Tensor, taking_part: Tensor | None = None) -> StepResult:
        """One control step of all rockets.

        Args:
            memory: what the actor returned along with the action.
            taking_part: (N,) bool, all if None. The others are idle and do not count.
        """
        step = self.env.step(action)
        self.episodes.add(step, taking_part)
        self.env_steps += self.env.num_envs if taking_part is None else int(taking_part.sum())
        over = step.terminated | step.truncated
        self.obs, self.memory = step.obs, memory * ~over.unsqueeze(-1)
        return step

    def detach(self) -> None:
        """Forget how the rockets got here, so that the next window has a graph of its own."""
        self.obs, self.memory = self.env.detach(), self.memory.detach()


class EpisodeStatistics:
    """Averages over the episodes that ended last, as many as there are rockets.

    An iteration is often shorter than an episode, so those that end within it can be a handful or
    none. Until the first one has ended there is nothing to report.
    """

    def __init__(self, env: RocketVecEnv):
        self.window = env.num_envs
        self.running = torch.zeros(env.num_envs, 3, device=env.device, dtype=env.dtype)     # cost, reward, steps
        self.ended = self.running.new_zeros(0, 4)                                           # and success

    @torch.no_grad()
    def add(self, step: StepResult, taking_part: Tensor | None = None) -> None:
        """Count one step of all rockets, or of those (N,) that take part."""
        new, over = torch.stack([step.cost, step.reward, torch.ones_like(step.cost)], dim=-1), step.terminated | step.truncated
        if taking_part is not None:
            new, over = new * taking_part.unsqueeze(-1), over & taking_part
        total = self.running + new
        if over.any():
            rows = torch.cat([total[over], step.success[over].unsqueeze(-1).to(total.dtype)], dim=-1)
            self.ended = torch.cat([self.ended, rows])[-self.window:]
            total = total * ~over.unsqueeze(-1)
        self.running = total

    def forget_flights(self) -> None:
        """Call after ``env.reset()``: the episodes in progress will not end."""
        self.running = torch.zeros_like(self.running)

    def metrics(self) -> dict[str, float]:
        """Per episode: ``cost`` and ``reward`` summed over it, ``episode_length`` in steps, and the ``success_rate``."""
        if not len(self.ended):
            return {}
        cost, reward, steps, success = self.ended.mean(dim=0).tolist()
        return {"cost": cost, "reward": reward, "episode_length": steps, "success_rate": success}


def descend(optimizer: torch.optim.Optimizer, loss: Tensor, limit: float) -> float:
    """One step against the gradient of ``loss``, which is first shortened to the norm ``limit``. Returns its norm before that."""
    optimizer.zero_grad()
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], limit))
    if not math.isfinite(norm):
        raise FloatingPointError("the gradient is not finite")
    optimizer.step()
    return norm


def faded(step_size: float, i: int, iterations: int) -> float:
    """The step size for iteration ``i``. It falls evenly to a tenth, so that the last iterations average out the noise of the others."""
    return step_size * (1.0 - (1.0 - _LAST_STEP) * min(1.0, i / max(1, iterations - 1)))
