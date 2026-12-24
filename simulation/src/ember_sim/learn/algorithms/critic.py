"""Learning what a state is worth.

A :class:`Critic` is a plain function from observations to discounted sums in real units. Its
optimiser, however, should see observations and values of about unit size. For the time of an update, the
outer layers of a network are therefore rewritten so that it takes and gives standardised numbers,
and back afterwards. What it computes stays the same, however far the statistics have moved, so neither a
critic nor a policy that already flies well is upset when they do. For the values this is PopArt
(van Hasselt et al. 2016, "Learning values across many orders of magnitude").
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import Tensor, nn

from ..policy import ActorNet

_MEMORY = 20.0      # batches after which statistics have mostly forgotten what came before
_HIDDEN = (64, 64)  # units per layer of a critic


def lambda_returns(signal: Tensor, after: Tensor, terminated: Tensor, over: Tensor, *, gamma: float, lam: float) -> Tensor:
    """What follows from each step on, discounted, as a mixture of measured and estimated values.

    ``R[t] = signal[t] + gamma * ((1 - lam) * after[t] + lam * R[t+1])``, the target of TD(lambda). Beyond the end of
    the window or of an episode that was cut short, ``after`` takes the place of the mixture. After a
    termination nothing follows. Subtracting the value of the state in which each step began gives the
    advantage of GAE(lambda).

    Args:
        signal: (T, N) cost or reward of each step.
        after: (T, N) value of the state each step led to, before any new episode began.
        terminated: (T, N) bool.
        over: (T, N) bool, the episode ended with this step, terminated or not.
    """
    returns, following = [], after[-1]
    for t in reversed(range(len(signal))):
        mixture = torch.where(over[t], after[t], (1.0 - lam) * after[t] + lam * following)
        following = signal[t] + gamma * torch.where(terminated[t], torch.zeros_like(mixture), mixture)
        returns.append(following)
    return torch.stack(returns[::-1])


class Moments(nn.Module):
    """Mean and standard deviation of the columns of recent batches.

    Recent, because in the course of a training rockets start ever more wildly and fly ever more calmly.

    Args:
        smallest: standard deviation given to columns that hardly change. Without it, the first real change of
            such a column would look enormous.
    """

    def __init__(self, columns: int, smallest: float):
        super().__init__()
        self.smallest = smallest
        self.register_buffer("mean", torch.zeros(columns))
        self.register_buffer("variance", torch.ones(columns))
        self.register_buffer("batches", torch.zeros(()))    # taken in so far, up to _MEMORY

    @property
    def std(self) -> Tensor:
        return self.variance.sqrt().clamp_min(self.smallest)

    @torch.no_grad()
    def update(self, batch: Tensor) -> None:
        """Take in a batch (n, columns)."""
        self.batches = (self.batches + 1.0).clamp(max=_MEMORY)
        share = 1.0 / self.batches
        variance, mean = torch.var_mean(batch, dim=0, correction=0)
        apart = mean - self.mean
        self.variance = (1.0 - share) * (self.variance + share * apart**2) + share * variance
        self.mean = self.mean + share * apart

    def standardise(self, values: Tensor) -> Tensor:
        return (values - self.mean) / self.std


class Critic(nn.Module):
    """``value = critic(obs)``: (..., obs_dim) to (...). Zero everywhere until it has learned something.

    Attributes:
        inputs, outputs: statistics of the observations and the returns it has learned from.
    """

    def __init__(self, obs_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        size = obs_dim
        for width in _HIDDEN:
            layers += [nn.Linear(size, width), nn.Tanh()]
            size = width
        self.net = nn.Sequential(*layers, nn.Linear(size, 1))
        self.inputs, self.outputs = Moments(obs_dim, 1e-2), Moments(1, 1e-8)

    def forward(self, obs: Tensor) -> Tensor:
        return self.net(obs).squeeze(-1) * (self.outputs.batches > 0)

    @contextmanager
    def learning(self, obs: Tensor, returns: Tensor) -> Iterator[tuple[Tensor, Tensor]]:
        """Get ready to learn from observations (..., obs_dim) and what followed them (...).

        ::

            with critic.learning(obs, returns) as (x, y):
                loss = (critic(x) - y).square().mean()      # as a share of the variance of the returns

        ``x`` and ``y`` are the arguments, standardised with statistics that now include them. The weights a critic
        is born with are meant for such numbers, whatever size the real ones are, so the first time they are taken as they are.
        """
        first, last, newborn = self.net[0], self.net[-1], self.outputs.batches == 0
        self.inputs.update(obs.flatten(0, -2))
        self.outputs.update(returns.reshape(-1, 1))
        if not newborn:
            _take_standardised(first.weight, first.bias, self.inputs)
            _give_standardised(last.weight, last.bias, self.outputs)
        try:
            yield self.inputs.standardise(obs), self.outputs.standardise(returns)
        finally:
            _take_real(first.weight, first.bias, self.inputs)
            _give_real(last.weight, last.bias, self.outputs)


@contextmanager
def standardised(actor: ActorNet, inputs: Moments) -> Iterator[None]:
    """Within this context the actor takes observations standardised with ``inputs``."""
    if len(actor.body):
        layer = actor.body[0].weight, actor.body[0].bias
    elif actor.cell is not None:
        layer = actor.cell.weight_ih, actor.cell.bias_ih
    else:
        layer = actor.head.weight, actor.head.bias
    _take_standardised(*layer, inputs)
    try:
        yield
    finally:
        _take_real(*layer, inputs)


# Four ways to rewrite a layer ``weight @ x + bias`` in place, two for its inputs and two for its outputs.


@torch.no_grad()
def _take_standardised(weight: Tensor, bias: Tensor, inputs: Moments) -> None:
    bias.add_(weight @ inputs.mean)
    weight.mul_(inputs.std)


@torch.no_grad()
def _take_real(weight: Tensor, bias: Tensor, inputs: Moments) -> None:
    weight.div_(inputs.std)
    bias.sub_(weight @ inputs.mean)


@torch.no_grad()
def _give_standardised(weight: Tensor, bias: Tensor, outputs: Moments) -> None:
    weight.div_(outputs.std)
    bias.sub_(outputs.mean).div_(outputs.std)


@torch.no_grad()
def _give_real(weight: Tensor, bias: Tensor, outputs: Moments) -> None:
    weight.mul_(outputs.std)
    bias.mul_(outputs.std).add_(outputs.mean)
