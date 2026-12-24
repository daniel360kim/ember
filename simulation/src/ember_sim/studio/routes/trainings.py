"""Trainings: the files that describe them, what can be known before one starts, and what a trained policy does."""

from __future__ import annotations

import re
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from ...runs import Run, RunStore
from ...spec import EnvironmentSpec, PidSpec, PolicySpec, TrainingSpec
from .. import container
from ..configs import ConfigError, absolute_paths, reason, validate
from ..deps import IndexDep, JobsDep, Physics, RunDep, StoreDep, WorkspaceDep
from ..documents import DocumentBody, document_router
from ..processes import JobConflict

router = APIRouter(dependencies=[Physics])
router.include_router(document_router("/trainings", "training", TrainingSpec, {"algorithm": lambda t: t.algorithm.type, "task": lambda t: t.task.type}))


# --- before it starts ----------------------------------------------------------------------------


@router.post("/trainings/check")
def check_training(body: DocumentBody, workspace: WorkspaceDep, store: StoreDep) -> dict[str, Any]:
    """Builds everything a training needs, without flying. Settings that do not go together are refused as the job would refuse them.

    ``spec`` has its vehicle inline. The weather is left out, which takes longest to prepare and cannot be wrong here.
    """
    import torch

    from ...learn.algorithms import make_algorithm
    from ...learn.env import RocketVecEnv
    from ...learn.policy import ActorNet

    spec = validate(TrainingSpec, body.spec)
    absolute_paths(spec.vehicle, [workspace.folder("vehicles")])
    absolute_paths(spec, [workspace.root])
    _find_policies(spec, store)
    spec = spec.model_copy(update={"environment": EnvironmentSpec()})
    try:
        env = RocketVecEnv(spec, device="cpu", compile=False)
        actor = ActorNet(spec.policy, env.obs_dim, env.act_dim)
        make_algorithm(spec.algorithm, env, actor, iterations=spec.iterations, generator=torch.Generator())
        if spec.init_from:
            _check_start(spec, store)
    except (ValueError, LookupError, OSError) as e:
        raise ConfigError.at(_field_named(reason(e), spec), reason(e)) from None
    return {**_network(env.controller(actor), spec), "episode": {"steps": env.max_episode_steps, "seconds": env.max_episode_steps * env.dt}}


def _find_policies(node: Any, store: RunStore) -> None:
    """Make run ids into the files of their policies, in place. In this process the run folder is not where ``load_policy`` would look."""
    from ...learn.policy import checkpoint_path

    if isinstance(node, PolicySpec):
        try:
            node.checkpoint = str(checkpoint_path(node.checkpoint, store))
        except FileNotFoundError as e:
            raise ConfigError(str(e)) from None
    elif isinstance(node, BaseModel):
        for name in type(node).model_fields:
            _find_policies(getattr(node, name), store)


def _check_start(spec: TrainingSpec, store: RunStore) -> None:
    from ...learn.policy import checkpoint_path, read_checkpoint

    theirs, ours = read_checkpoint(checkpoint_path(spec.init_from, store))["policy"], spec.policy.model_dump(mode="json")
    if other := [name for name in ours if theirs.get(name) != ours[name]]:
        raise ValueError(f"policy.{other[0]} has to be {theirs.get(other[0])!r}, as in the policy it starts from")


def _field_named(message: str, spec: TrainingSpec) -> str:
    """The first field that a message mentions, such as ``task.initial_tilt_deg``, or none."""
    known = spec.model_dump(mode="json")
    for word in re.findall(r"[a-z][a-z_0-9]*(?:\.[a-z][a-z_0-9]*)*", message):
        node: Any = known
        for part in word.split("."):
            node = node.get(part, known) if isinstance(node, dict) else known
        if node is not known and ("." in word or "_" in word):
            return word
    return ""


def _network(policy: Any, spec: TrainingSpec) -> dict[str, Any]:
    """Size of a policy, what goes into it and comes out, and whether the flight computer could run it."""
    from ...control.guidance import build_guidance
    from ...deploy.cpp import NotExportable, check_exportable
    from ...deploy.cpp_code import Surroundings
    from ...deploy.estimate import estimate_cost
    from ...deploy.export import Cost
    from ...spec import GuidanceSpec

    interface, actor = policy.interface, policy.actor
    hidden = [] if interface.spec.type == "linear" else list(interface.spec.hidden)
    try:
        check_exportable(policy, Surroundings(build_guidance(getattr(spec.task, "guidance", GuidanceSpec()))))
        obstacle = None
    except NotExportable as e:
        obstacle = str(e)
    return {
        "inputs": interface.observer.labels, "sizes": [interface.obs_dim, *hidden, interface.act_dim], "weights": sum(p.numel() for p in actor.parameters()),
        "period": interface.facts.dt, "cost": {**asdict(estimate_cost(policy)), "rule": Cost.RULE}, "obstacle": obstacle,
    }


# --- what came out --------------------------------------------------------------------------------


@router.get("/algorithms")
def list_algorithms(index: IndexDep, store: StoreDep) -> dict[str, list[dict[str, Any]]]:
    """The trainings of this workspace by the algorithm they use, newest first, to tell from experience which one to choose."""
    found: dict[str, list[dict[str, Any]]] = {}
    for run_id, entry in index.scan().items():
        if entry.info["kind"] == "train" and (facts := _facts(store.root / run_id)):
            found.setdefault(facts["algorithm"], []).append({"id": run_id, "vehicle": facts["vehicle"], "task": facts["task"]})
    return found


@lru_cache(maxsize=1024)
def _facts(folder: Path) -> dict[str, str] | None:
    """What a training was asked for. The configuration of a run never changes, and reading it takes some milliseconds."""
    try:
        config = Run(folder).config
        return {"algorithm": config["algorithm"]["type"], "task": config["task"]["type"], "vehicle": config["vehicle"]["name"]}
    except (OSError, KeyError, TypeError):
        return None     # of another version of Ember, or deleted a moment ago


@router.get("/runs/{run_id}/policy")
def get_policy(run: RunDep, checkpoint: str = "best.pt") -> Response:
    """A checkpoint: how large it is, and where it turns the nozzle, next to the PID of the flight computer."""
    from ...control.factory import build_controller
    from ...learn.control_law import control_law
    from ...learn.env import build_vehicle
    from ...learn.policy import load_policy, read_checkpoint

    path = _checkpoint(run, checkpoint)
    spec = TrainingSpec.model_validate(run.config)
    calm = spec.model_copy(update={"environment": EnvironmentSpec()})
    vehicle = build_vehicle(calm)
    policy = load_policy(path, vehicle).double()
    facts, extra = policy.interface.facts, read_checkpoint(path).get("extra", {})
    law = control_law(policy, vehicle, facts)
    pid = control_law(build_controller(PidSpec(), vehicle, dt=facts.dt), vehicle, facts)
    header = {
        "checkpoint": checkpoint, **{name: extra.get(name) for name in ("iteration", "env_steps", "minutes")}, **_network(policy, spec),
        "gimbal_limit": facts.gimbal_limit, "burn_time": facts.burn_time, "gains": law.gains, "centre": law.centre, "pid_gains": pid.gains[0, 0],
    }
    single = lambda values: np.asarray(values, np.float32)  # noqa: E731
    arrays = {"time": law.time, "tilt": law.tilt, "rate": law.rate, "command": law.command, "pid": pid.command[0, 0]}
    return Response(container.encode(header, {name: single(values) for name, values in arrays.items()}), media_type=container.MEDIA_TYPE)


def _checkpoint(run: Run, name: str) -> Path:
    if run.info["kind"] != "train":
        raise HTTPException(409, f"run {run.id} is not a training")
    if name not in run.checkpoints():
        raise HTTPException(404, f"run {run.id} has no checkpoint {name!r}")
    return run.path / "checkpoints" / name


@router.post("/runs/{run_id}/resume")
def resume_run(run: RunDep, jobs: JobsDep) -> dict[str, Any]:
    """Go on with a training that was stopped or has failed, from its last checkpoint."""
    if run.info["kind"] != "train":
        raise JobConflict(f"run {run.id} is not a training; start it again instead")
    if "last.pt" not in run.checkpoints():
        raise JobConflict(f"run {run.id} has no checkpoint to go on from")
    jobs.resume(run)
    return run.info
