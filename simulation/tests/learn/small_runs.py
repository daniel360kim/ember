"""Training set-ups small enough for tests. The vehicle is compiled once per task."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from ember_sim.io.v1_yaml import load_vehicle
from ember_sim.learn.env import RocketVecEnv, build_vehicle
from ember_sim.learn.policy import ActorNet
from ember_sim.sim.vehicle import Vehicle
from ember_sim.spec import AscentTask, DispersionSpec, EstimatorSpec, LandingTask, PolicyNetSpec, TrainingSpec

F64 = torch.float64
CONFIGS = Path(__file__).resolve().parents[2] / "configs"
NOMINAL = DispersionSpec(enabled=False)


def training(task: AscentTask | LandingTask | None = None, *, envs: int = 4, estimator: str = "truth", policy: PolicyNetSpec | None = None, **kw) -> TrainingSpec:
    return TrainingSpec(
        vehicle=load_vehicle(CONFIGS / "vehicles" / "atlas.yaml"), task=task or AscentTask(), num_envs=envs,
        estimator=EstimatorSpec(type=estimator), policy=policy or PolicyNetSpec(), **kw)


@functools.cache
def atlas(task: str = "ascent", *, free_play: bool = True) -> Vehicle:
    spec = training(LandingTask() if task == "landing" else AscentTask())
    if not free_play:
        spec.vehicle.stages[0].motors[0].gimbal.backlash_deg = 0.0
    return build_vehicle(spec)


def make_env(spec: TrainingSpec, vehicle: Vehicle | None = None, *, dtype: torch.dtype = torch.float32, compile: bool = False) -> RocketVecEnv:
    return RocketVecEnv(spec, vehicle or atlas(spec.task.type), dtype=dtype, compile=compile, device="cpu")


def lively_actor(env: RocketVecEnv, seed: int = 0) -> ActorNet:
    """An untrained network whose outputs are not negligible."""
    torch.manual_seed(seed)
    actor = ActorNet(env.spec.policy, env.obs_dim, env.act_dim).to(env.dtype)
    with torch.no_grad():
        actor.head.weight.mul_(30.0)
    return actor
