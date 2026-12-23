"""What a policy will ask of the flight computer, known before anybody has trained or exported it."""

from __future__ import annotations

from torch import nn

from ..learn.policy import PolicyController
from .cpp import CppSource
from .export import Cost


def estimate_cost(policy: PolicyController) -> Cost:
    """The figures that an export will report, by the same rule, from the shape of the network alone.

    What the code around the network keeps in memory is left out. It takes a few dozen bytes.
    """
    actor = policy.actor
    layers = [m.out_features for m in actor.body if isinstance(m, nn.Linear)]
    recurrent = 3 * actor.memory_size if actor.cell is not None else 0      # reset gate, update gate and candidate
    functions = (sum(layers) if actor.spec.activation != "relu" else 0) + recurrent + actor.act_dim
    scratch = sum(layers) + 2 * recurrent + actor.memory_size
    past = policy.interface.observer.size if policy.interface.observer.history > 1 else 0
    source = CppSource(
        "", "", "", numbers=sum(p.numel() for p in actor.parameters()), object_bytes=4 * (scratch + past),
        multiply_adds=sum(p.numel() for p in actor.parameters() if p.dim() == 2), functions=functions,
    )
    return Cost.of(source, policy.dt)
