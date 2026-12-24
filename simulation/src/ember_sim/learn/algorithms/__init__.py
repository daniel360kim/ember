"""Training algorithms, looked up by the ``type`` of their specification."""

from __future__ import annotations

import importlib

import torch

from ...spec.base import Spec
from ..env import RocketVecEnv
from ..policy import ActorNet
from .base import Algorithm

#: type in the specification -> "module:class"; imported on first use
ALGORITHMS = {
    "bptt": "bptt:Bptt",
    "shac": "shac:Shac",
    "ppo": "ppo:Ppo",
    "sac": "sac:Sac",
    "es": "es:EvolutionStrategy",
    "imitation": "imitation:Imitation",
}


def make_algorithm(spec: Spec, env: RocketVecEnv, actor: ActorNet, *, iterations: int, generator: torch.Generator) -> Algorithm:
    """The algorithm that ``spec`` (the section ``algorithm`` of a training specification) asks for."""
    module, name = ALGORITHMS[spec.type].split(":")
    cls = getattr(importlib.import_module(f".{module}", __package__), name)
    return cls(spec, env, actor, iterations=iterations, generator=generator)


__all__ = ["ALGORITHMS", "Algorithm", "make_algorithm"]
