"""Soft actor-critic: every transition is learned from many times.

Haarnoja et al., "Soft Actor-Critic Algorithms and Applications", arXiv:1812.05905. The policy
maximises reward plus a bonus for staying random, so it explores by itself and stops where
randomness costs too much. Two critics learn what an action is worth, and the lower opinion of the two counts.

*Ends of episodes.* Nothing follows a lost rocket, so its last action is worth its reward and no more. An
episode that is cut at burnout, or because time is up, goes on as far as the critics are concerned: they add
the value of the state it was cut in (``StepResult.final_obs``). Were it treated like a loss, a policy that cannot
see the clock would be punished at random for getting there.

*Looking ahead.* The nozzle answers a command after some five control steps, and values that travel back
through time by a single step per update take long to get there. So a critic learns from the rewards of the
next few steps together, and only then from what it thinks itself. Those steps were flown by an older policy, which
matters little over so short a time. After 130 000 control steps on the Atlas 97 percent of the flights
succeed that way, and 80 percent with single steps.

*Keeping calm.* At 100 Hz a single command makes far less difference than the critics can tell, so nothing
in their judgement keeps a policy from jerking the nozzle to and fro at every tick. Therefore it also pays for the
difference between its answers to two successive observations (Mysore et al., "Regularizing Action Policies
for Smooth Control with Reinforcement Learning", ICRA 2021). On the Atlas the mean speed of the nozzle command
falls from 260 to 20 degrees per second by that, and the cost of a flight by half.

*Units.* The critics predict a weighted mean of the future reward per second, not its sum per step. That
is about 1 for a perfect flight whatever the control rate and the discount.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from ...spec.training import SacSpec
from ..env import StepResult
from .base import Algorithm, EpisodeStatistics, faded

_STEPS = 64                     # control steps of every rocket in an iteration
_AHEAD = 8                      # control steps whose rewards a critic is shown
_CRITIC = (128, 128)            # hidden layers
_SPREAD = (-5.0, 1.0)           # range of the logarithm of the standard deviation, before squashing
_FIRST_SPREAD = -1.0
_FIRST_TEMPERATURE = 0.01       # in units of the critics: reward per second
_CALM = 0.3                     # the same units, for a policy that changes its mind by a whole unit of action from tick to tick


class Replay:
    """The last control steps of all rockets, on the device where they are simulated.

    Args:
        steps: how many are kept of each rocket.
        obs: the first observation (rockets, obs_dim), for its size, precision and device.
    """

    def __init__(self, steps: int, obs: Tensor, act_dim: int):
        self.steps, self.rockets = steps, len(obs)
        blank = lambda *width, **kind: obs.new_zeros(steps, self.rockets, *width, **kind)  # noqa: E731
        self.obs, self.after, self.action = blank(obs.shape[1]), blank(obs.shape[1]), blank(act_dim)
        self.reward, self.terminated, self.over = blank(), blank(dtype=torch.bool), blank(dtype=torch.bool)
        self.written = 0        # steps, ever

    def __len__(self) -> int:
        """Remembered transitions."""
        return min(self.written, self.steps) * self.rockets

    def add(self, obs: Tensor, action: Tensor, step: StepResult) -> None:
        """What ``action`` led to for all rockets."""
        k = self.written % self.steps
        self.obs[k], self.action[k], self.after[k], self.reward[k] = obs, action, step.final_obs, step.reward
        self.terminated[k], self.over[k] = step.terminated, step.terminated | step.truncated
        self.written += 1

    def sample(self, count: int, ahead: int, gamma: float, generator: torch.Generator) -> tuple[Tensor, ...]:
        """``count`` moments, drawn with replacement, and what became of them.

        Returns:
            Observation, action, discounted sum of the rewards of the next ``ahead`` steps or up to the end of the
            episode, the observation after them, the discount of whatever follows, zero for a lost rocket, and the
            observation one step on.
        """
        known = min(self.written, self.steps)
        start = torch.randint(known - ahead + 1, (count,), generator=generator, device=generator.device) + self.written - known
        rocket = torch.randint(self.rockets, (count,), generator=generator, device=generator.device)
        when = (start + torch.arange(ahead, device=start.device)[:, None]) % self.steps       # (ahead, count)
        # A step counts as long as the episode has not ended before it.
        flying = (~self.over[when, rocket]).cumprod(dim=0)
        counts = torch.cat([torch.ones_like(flying[:1]), flying[:-1]])
        weight = gamma ** torch.arange(ahead, device=start.device, dtype=self.reward.dtype)
        last = counts.sum(dim=0) - 1
        end = when.gather(0, last[None])[0]
        discount = gamma * weight[last] * ~self.terminated[end, rocket]
        rewards = weight @ (counts * self.reward[when, rocket])
        return self.obs[when[0], rocket], self.action[when[0], rocket], rewards, self.after[end, rocket], discount, self.after[when[0], rocket]


class TwinCritic(nn.Module):
    """``values = critic(obs, action)``: two independent opinions, (2, n)."""

    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()

        def network() -> nn.Sequential:
            layers, size = [], obs_dim + act_dim
            for width in _CRITIC:
                # Normalised layers keep the values of actions that nobody has tried from running away.
                layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.ReLU()]
                size = width
            return nn.Sequential(*layers, nn.Linear(size, 1))

        self.both = nn.ModuleList([network(), network()])

    def forward(self, obs: Tensor, action: Tensor) -> Tensor:
        x = torch.cat([obs, action], dim=-1)
        return torch.stack([critic(x).squeeze(-1) for critic in self.both])


class Sac(Algorithm):
    """The mean of the policy is the deployable network itself. While training, a second output layer on the same
    features says how far to stray from it."""

    spec: SacSpec

    def __init__(self, spec, env, actor, *, iterations, generator):
        super().__init__(spec, env, actor, iterations=iterations, generator=generator)
        if actor.memory_size:
            raise ValueError("'sac' learns from single remembered steps, in which a recurrent policy has no past; "
                             "use policy.type 'mlp' with a policy.history of a few steps, or train the 'gru' with 'shac', 'ppo' or 'imitation'")
        if spec.gamma >= 1.0:
            raise ValueError("algorithm.gamma has to be below 1 for 'sac', because its critics look ahead without end; try 0.99")
        like = dict(device=env.device, dtype=env.dtype)
        self.spread = nn.Linear(actor.head.in_features, env.act_dim).to(**like)
        nn.init.zeros_(self.spread.weight)
        nn.init.constant_(self.spread.bias, _FIRST_SPREAD)
        self.critic = TwinCritic(env.obs_dim, env.act_dim).to(**like)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_temperature = torch.tensor(math.log(_FIRST_TEMPERATURE), requires_grad=True, **like)
        self.optimizers = {
            "actor": torch.optim.Adam([*actor.parameters(), *self.spread.parameters()], lr=spec.learning_rate),
            "critic": torch.optim.Adam(self.critic.parameters(), lr=spec.learning_rate),
            "temperature": torch.optim.Adam([self.log_temperature], lr=spec.learning_rate),
        }
        self.per_second = (1.0 - spec.gamma) / env.dt      # from a discounted sum of rewards to their weighted mean per second
        self.target_entropy = -float(env.act_dim) if spec.target_entropy is None else spec.target_entropy
        self.replay: Replay | None = None
        self.episodes = EpisodeStatistics(env)
        self.updates = 0

    def iterate(self, i: int) -> dict[str, float]:
        spec, env = self.spec, self.env
        if self.replay is None:
            self._obs = env.reset()
            self.replay = Replay(max(spec.buffer // env.num_envs, 2 * _AHEAD), self._obs, env.act_dim)
        enough = min(max(spec.warmup, _AHEAD * env.num_envs), self.replay.steps * env.num_envs)
        rate = faded(spec.learning_rate, i, self.iterations)
        for optimizer in self.optimizers.values():
            optimizer.param_groups[0]["lr"] = rate
        obs, losses = self._obs, []
        for _ in range(_STEPS):
            learning = len(self.replay) >= enough
            with torch.no_grad():
                action = self._sample(obs)[0] if learning or self.updates else 2.0 * self._uniform(obs) - 1.0
                step = env.step(action)
            self.replay.add(obs, action, step)
            self.episodes.add(step)
            obs = step.obs
            if learning:
                losses += [self._learn(*self.replay.sample(spec.batch, _AHEAD, spec.gamma, self.generator)) for _ in range(spec.updates_per_step)]
        self._obs = obs
        self.env_steps += _STEPS * env.num_envs
        averages = {name: torch.stack([loss[name] for loss in losses]).mean().item() for name in (losses[0] if losses else ())}
        return {**self.episodes.metrics(), **averages, "learning_rate": rate}

    def _uniform(self, obs: Tensor) -> Tensor:
        return torch.rand(len(obs), self.env.act_dim, generator=self.generator, device=obs.device, dtype=obs.dtype)

    def _mean(self, obs: Tensor) -> Tensor:
        """What the finished policy would do."""
        return self.actor(obs, obs[:, :0])[0]

    def _sample(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Actions (n, act_dim) of the random policy, and the logarithm of their probability density (n,)."""
        features = self.actor.body(obs)
        mean, spread = self.actor.head(features), self.spread(features).clamp(*_SPREAD)
        noise = torch.randn(mean.shape, generator=self.generator, device=mean.device, dtype=mean.dtype)
        latent = mean + spread.exp() * noise
        density = -0.5 * noise**2 - spread - 0.5 * math.log(2.0 * math.pi)
        squashing = 2.0 * (math.log(2.0) - latent - softplus(-2.0 * latent))     # log of the slope of tanh
        return torch.tanh(latent), (density - squashing).sum(dim=-1)

    def _learn(self, obs: Tensor, action: Tensor, rewards: Tensor, after: Tensor, discount: Tensor, following: Tensor) -> dict[str, Tensor]:
        """One gradient step for each of critics, policy and temperature. See :meth:`Replay.sample` for the arguments."""
        temperature = self.log_temperature.detach().exp()
        values = self.critic(obs, action)
        with torch.no_grad():
            next_action, density = self._sample(after)
            future = self.target(after, next_action).amin(dim=0) - temperature * density
            goal = self.per_second * rewards + discount * future
        critic_loss = 0.5 * (values - goal).square().mean(dim=1).sum()
        self._descend("critic", critic_loss)

        own, density = self._sample(obs)
        jump = self._mean(following) - self._mean(obs)
        actor_loss = (temperature * density - self.critic(obs, own).amin(dim=0) + _CALM * jump.square().sum(dim=-1)).mean()
        self._descend("actor", actor_loss)
        excess = -density.detach().mean() - self.target_entropy
        self._descend("temperature", self.log_temperature * excess)

        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.critic.parameters()):
                slow.lerp_(fast, self.spec.tau)
        self.updates += 1
        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(), "value": values.detach().mean(),
                "entropy": -density.detach().mean(), "temperature": temperature}

    def _descend(self, which: str, loss: Tensor) -> None:
        """One step on the parameters of one optimiser, without touching the gradients of the others."""
        optimizer = self.optimizers[which]
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        for p, gradient in zip(parameters, torch.autograd.grad(loss, parameters)):
            p.grad = gradient
        optimizer.step()

    def state_dict(self) -> dict[str, Any]:
        """Without the remembered transitions, which can be a gigabyte. A resumed run collects new ones first."""
        return {
            "spread": self.spread.state_dict(), "critic": self.critic.state_dict(), "target": self.target.state_dict(),
            "log_temperature": self.log_temperature.detach(), "updates": self.updates,
            "optimizers": {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ("spread", "critic", "target"):
            getattr(self, name).load_state_dict(state[name])
        self.log_temperature.data.copy_(state["log_temperature"])
        self.updates = state["updates"]
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
