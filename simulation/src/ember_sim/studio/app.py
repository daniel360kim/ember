"""The Studio's web server: the API of docs/studio-api.md and the web application."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..geometry.build import cad_read_by
from ..runs import RunStore
from .cad_reader import CadReader
from .configs import ConfigError
from .frontend import add_front_end
from .live import RunIndex
from .preview import Previews
from .processes import JobConflict, JobRunner
from .routes import routers
from .security import BodyLimit, Guard
from .workspace import NotFound, Workspace

SWEEP_EVERY = 5.0  # s between looks for runs whose process has died


def create_app(
    workspace: Workspace | str | Path, runs: RunStore | str | Path | None = None, *, token: str | None = None, max_jobs: int = 2,
) -> FastAPI:
    """Build the server.

    Args:
        workspace: folder with ``configs/``.
        runs: where runs live; by default ``$EMBER_RUNS`` or ``runs`` in the workspace.
        token: when set, any host name is served but every client must present this token.
            Without it only loopback addresses are served.
        max_jobs: heavy jobs that run at the same time.
    """
    workspace = workspace if isinstance(workspace, Workspace) else Workspace(workspace)
    workspace.use_motors()
    store = runs if isinstance(runs, RunStore) else RunStore(runs or os.environ.get("EMBER_RUNS") or workspace.root / "runs")
    index = RunIndex(store)
    jobs = JobRunner(store, cwd=workspace.root, max_heavy=max_jobs)
    previews = Previews(store)
    cad_reader = CadReader()

    def sweep() -> None:
        jobs.sweep({run_id: entry.info for run_id, entry in index.scan().items()})
        cad_reader.retire()

    async def keep_sweeping() -> None:
        while True:
            await asyncio.to_thread(sweep)
            await asyncio.sleep(SWEEP_EVERY)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # The physics takes seconds to import. It loads while the browser opens, not when the user first needs it.
        previews.get_ready()
        sweeping = asyncio.create_task(keep_sweeping())
        with cad_read_by(cad_reader):
            yield
        sweeping.cancel()
        cad_reader.close()
        await asyncio.gather(asyncio.to_thread(jobs.close), asyncio.to_thread(previews.close))

    # The interactive documentation pages load scripts from the internet, so they stay off.
    app = FastAPI(title="Ember Studio", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.workspace, app.state.runs, app.state.index, app.state.jobs, app.state.previews = workspace, store, index, jobs, previews
    app.state.cad_reader = cad_reader
    app.add_middleware(BodyLimit)
    app.add_middleware(Guard, token=token)
    app.add_exception_handler(ConfigError, _config_error)
    app.add_exception_handler(RequestValidationError, _bad_request)
    app.add_exception_handler(NotFound, _not_found)
    app.add_exception_handler(JobConflict, _conflict)
    app.add_exception_handler(ImportError, _not_installed)
    app.add_exception_handler(Exception, _crash)
    for router in routers():
        app.include_router(router, prefix="/api")
    add_front_end(app)
    return app


async def _config_error(_: Request, e: ConfigError) -> JSONResponse:
    return JSONResponse({"detail": e.detail, "errors": e.errors}, 422)


async def _bad_request(request: Request, e: RequestValidationError) -> JSONResponse:
    # A location starts with where the value was (body, query, path); of broken JSON only the offset is known.
    errors = [{"path": "" if x["type"] == "json_invalid" else ".".join(map(str, x["loc"][1:])), "message": x["msg"]} for x in e.errors()]
    return await _config_error(request, ConfigError(ConfigError.at(**errors[0]).detail, errors))


async def _not_found(_: Request, e: NotFound) -> JSONResponse:
    return JSONResponse({"detail": str(e)}, 404)


async def _conflict(_: Request, e: JobConflict) -> JSONResponse:
    return JSONResponse({"detail": str(e)}, 409)


async def _not_installed(_: Request, e: ImportError) -> JSONResponse:
    # Optional packages are imported where they are used, with a message that says how to install them.
    return JSONResponse({"detail": str(e)}, 501)


async def _crash(_: Request, e: Exception) -> JSONResponse:
    # The traceback goes to the terminal: starlette raises the exception again after this answer.
    return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, 500)
