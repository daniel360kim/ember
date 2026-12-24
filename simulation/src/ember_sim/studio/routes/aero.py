"""Results of flow solvers, and the aerodynamic databases made of them."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...runs import Run, json_safe
from ..aerodata import SUFFIXES, describe_database, describe_run, run_database
from ..deps import IndexDep, Physics, StoreDep, WorkspaceDep

router = APIRouter(prefix="/aero", dependencies=[Physics])


class FromRun(BaseModel):
    run: str


@router.get("/runs")
def list_aero_runs(index: IndexDep, store: StoreDep) -> list[dict[str, Any]]:
    return json_safe([describe_run(Run(store.root / run_id)) for run_id, entry in index.scan().items() if entry.info["kind"] == "aero"])


@router.get("/databases")
def list_databases(workspace: WorkspaceDep) -> list[dict[str, Any]]:
    return json_safe([describe_database(path) for path in workspace.files("aero", SUFFIXES).values()])


@router.post("/databases", status_code=201)
def keep_database(body: FromRun, workspace: WorkspaceDep, store: StoreDep) -> dict[str, Any]:
    """Copy the database of a run to where vehicles can refer to it. Doing it again brings the copy up to date."""
    try:
        run = store.get(body.run)
    except KeyError as e:
        raise HTTPException(404, e.args[0]) from None
    path = workspace.save("aero", run.id, run_database(run).read_bytes(), SUFFIXES)
    return json_safe(describe_database(path))

