"""What an endpoint can ask for by annotating a parameter."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException
from starlette.requests import HTTPConnection

from ..runs import Run, RunStore
from .live import RunIndex
from .preview import Previews
from .processes import JobRunner
from .workspace import Workspace


def _workspace(connection: HTTPConnection) -> Workspace:
    return connection.app.state.workspace


def _store(connection: HTTPConnection) -> RunStore:
    return connection.app.state.runs


def _index(connection: HTTPConnection) -> RunIndex:
    return connection.app.state.index


def _jobs(connection: HTTPConnection) -> JobRunner:
    return connection.app.state.jobs


def _previews(connection: HTTPConnection) -> Previews:
    return connection.app.state.previews


WorkspaceDep = Annotated[Workspace, Depends(_workspace)]
StoreDep = Annotated[RunStore, Depends(_store)]
IndexDep = Annotated[RunIndex, Depends(_index)]
JobsDep = Annotated[JobRunner, Depends(_jobs)]
PreviewsDep = Annotated[Previews, Depends(_previews)]


def _run(run_id: str, store: StoreDep) -> Run:
    try:
        return store.get(run_id)
    except KeyError as e:
        raise HTTPException(404, e.args[0]) from None


#: The run named by ``{run_id}`` in the path
RunDep = Annotated[Run, Depends(_run)]
