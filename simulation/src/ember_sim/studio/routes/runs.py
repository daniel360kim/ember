"""Runs: starting, following and reading back every long computation.

Result files a job leaves in its run directory for the endpoints below::

    artifacts/flights/<n>.npz   sim.result.Flight, n counts from 0 (the nominal flight)
    artifacts/flights.json      {"flights": [summary of flight 0, ...], "statistics": {...}, "saved": [n, ...]}
    artifacts/flow/<n>.npz      aero.solution.FlowSolution
    artifacts/flow.json         [what to show in a list of solutions, one object per file]
    artifacts/database.json     aero.database.AeroDatabase of an aero run
"""

from __future__ import annotations

import json
import zipfile
from mimetypes import guess_type
from pathlib import Path
from typing import Any, Callable, TypeVar

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from ...jobs import JOBS, create_job
from ...runs import FINAL, Run, Snapshot
from ...runs import json_safe
from ...sim.result import Flight
from ...spec.base import Spec
from .. import container
from ..configs import SUFFIXES, ConfigError, absolute_paths, validate
from ..deps import IndexDep, JobsDep, RunDep, StoreDep, WorkspaceDep
from ..ensemble import ensemble
from ..workspace import NotFound, Workspace

router = APIRouter(prefix="/runs")

T = TypeVar("T")

_SCRIPTABLE = {"text/html", "application/xhtml+xml", "image/svg+xml", "text/xml", "application/xml"}


class NewRun(BaseModel):
    kind: str
    config: dict[str, Any]


class RunName(BaseModel):
    name: str = Field(min_length=1, max_length=200)


# --- list and life cycle -----------------------------------------------------------------


@router.get("")
def list_runs(index: IndexDep, kind: str | None = None) -> list[dict[str, Any]]:
    return [entry.info for entry in index.scan().values() if kind is None or entry.info["kind"] == kind]


@router.post("", status_code=201)
def start_run(body: NewRun, workspace: WorkspaceDep, store: StoreDep, jobs: JobsDep, index: IndexDep) -> dict[str, Any]:
    run = create_job(store, body.kind, _job_config(body, workspace))
    jobs.submit(run)
    index.announce(run.id)
    return run.info


def _job_config(body: NewRun, workspace: Workspace) -> Spec:
    """The validated configuration with its vehicle inline, so that the run stays as it is when the vehicle file changes."""
    if body.kind not in JOBS:
        raise ConfigError.at("kind", f"{body.kind!r} is not one of {', '.join(JOBS)}")
    config = dict(body.config)
    if isinstance(vehicle_id := config.get("vehicle"), str):
        for suffix in SUFFIXES:
            vehicle_id = vehicle_id.removesuffix(suffix)
        try:
            config["vehicle"] = workspace.read_vehicle(vehicle_id).model_dump(mode="json", by_alias=True)
        except NotFound as e:
            raise ConfigError.at("vehicle", str(e)) from None
    spec = validate(JOBS[body.kind][0], config)
    absolute_paths(spec.vehicle, [workspace.folder("vehicles")])
    absolute_paths(spec, [workspace.root])
    return spec


@router.get("/{run_id}")
def get_run(run: RunDep) -> dict[str, Any]:
    return {"info": run.info, "config": run.config, "checkpoints": run.checkpoints(), "snapshots": run.snapshots(), "artifacts": _artifacts(run)}


def _artifacts(run: Run) -> list[str]:
    """Paths under artifacts/, without the flights and flow solutions, which have their own lists."""
    root = run.path / "artifacts"
    files = (p.relative_to(root) for p in root.rglob("*") if p.is_file())
    return sorted(p.as_posix() for p in files if p.parts[0] not in ("flights", "flow"))


@router.patch("/{run_id}")
def rename_run(run: RunDep, body: RunName) -> dict[str, Any]:
    return run.update(name=body.name)


@router.delete("/{run_id}")
def delete_run(run: RunDep, store: StoreDep) -> dict[str, str]:
    try:
        store.delete(run.id)
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    return {"id": run.id}


@router.post("/{run_id}/stop")
def stop_run(run: RunDep, jobs: JobsDep) -> dict[str, Any]:
    jobs.stop(run)
    return run.info


# --- streams -----------------------------------------------------------------------------


@router.get("/{run_id}/metrics")
def get_metrics(run: RunDep, since: int = Query(0, ge=0)) -> dict[str, Any]:
    rows = run.metrics(since)
    return {"rows": rows, "next": since + len(rows)}


@router.get("/{run_id}/log")
def get_log(run: RunDep, since: int = Query(0, ge=0)) -> dict[str, Any]:
    rows = run.messages(since)
    return {"rows": rows, "next": since + len(rows)}


# --- results -----------------------------------------------------------------------------


@router.get("/{run_id}/flights")
def list_flights(run: RunDep) -> dict[str, Any]:
    return _read_json(run, "flights.json", {"flights": [], "statistics": {}, "saved": []})


@router.get("/{run_id}/flights/{n}")
def get_flight(run: RunDep, n: int, channels: str | None = None) -> Response:
    flight = _load(Flight.load, run.path / "artifacts" / "flights" / f"{n}.npz", f"flight {n}")
    return _binary(container.flight_message(flight, channels.split(",") if channels is not None else None))


@router.get("/{run_id}/ensemble")
def get_ensemble(
    run: RunDep, channels: str, points: int = Query(200, ge=2, le=2000), end: float | None = Query(None, gt=0),
) -> Response:
    """The saved flights of a batch on a common clock."""
    files = {n: run.path / "artifacts" / "flights" / f"{n}.npz" for n in list_flights(run).get("saved", [])}
    arrays = ensemble(list(files.values()), channels.split(","), points, end)
    return _binary(container.encode({"flights": list(files)}, arrays))


@router.get("/{run_id}/snapshots/{iteration}")
def get_snapshot(run: RunDep, iteration: int) -> Response:
    return _binary(container.snapshot_message(_load(Snapshot.load, run.path / "rollouts" / f"{iteration}.npz", f"snapshot {iteration}")))


@router.get("/{run_id}/flow")
def list_flow(run: RunDep) -> list[Any]:
    return _read_json(run, "flow.json", [])


@router.get("/{run_id}/flow/{n}")
def get_flow(run: RunDep, n: int) -> Response:
    from ...aero.solution import FlowSolution

    return _binary(container.flow_message(_load(FlowSolution.load, run.path / "artifacts" / "flow" / f"{n}.npz", f"flow solution {n}")))


@router.get("/{run_id}/artifacts/{path:path}")
def get_artifact(run: RunDep, path: str) -> Response:
    root = (run.path / "artifacts").resolve()
    file = (root / path.replace("\0", "")).resolve()  # follows links, so that they cannot lead out either
    if not file.is_relative_to(root) or not file.is_file():
        raise HTTPException(404, f"run {run.id} has no artifact {path!r}")
    media_type = guess_type(file.name)[0] or "application/octet-stream"
    headers = {"cache-control": "no-cache"}
    if media_type in _SCRIPTABLE:
        headers["content-security-policy"] = "sandbox"  # a report in a run somebody else sent must not act as the Studio
    if run.info["status"] in FINAL:
        return FileResponse(file, headers=headers, media_type=media_type)
    # The job may still append to the file, which would contradict the length that FileResponse announces.
    return Response(file.read_bytes(), headers=headers, media_type=media_type)


def _read_json(run: Run, name: str, missing: T) -> T:
    path = run.path / "artifacts" / name
    return json_safe(json.loads(path.read_bytes())) if path.is_file() else missing


def _load(load: Callable[[Path], T], path: Path, what: str) -> T:
    try:
        return load(path)
    except FileNotFoundError:
        raise HTTPException(404, f"there is no {what}") from None
    except (zipfile.BadZipFile, EOFError):
        raise HTTPException(409, f"{what} is still being written") from None


def _binary(message: bytes) -> Response:
    return Response(message, media_type=container.MEDIA_TYPE)
