"""The web application: requests, live feed and the built pages."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from starlette.staticfiles import StaticFiles

from ..assistant.chat import Assistant
from ..core.station import Station
from .routes import create_routes
from .security import BodyLimit, Guard

STATIC = Path(__file__).parent.parent / "static"

_MISSING = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Ember ground station</title>
<style>body { font: 16px/1.5 system-ui, sans-serif; max-width: 40rem; margin: 15vh auto; padding: 0 1rem }</style>
<h1>The pages have not been built</h1>
<p>The ground station is running, but there is nothing to show. Build the pages once with Node 20 or newer:</p>
<pre>cd ground_station/web
npm install
npm run build</pre>
<p>and reload this page.</p>
</html>
"""


def create_app(station: Station, static: Path = STATIC) -> FastAPI:
    assistant = Assistant(station)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        assistant.stop()
        await anyio.to_thread.run_sync(station.close)     # keeps the recording

    app = FastAPI(title="Ember ground station", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(create_routes(station, assistant))
    files = StaticFiles(directory=static, check_dir=False)

    @app.get("/{path:path}", include_in_schema=False)
    async def page(path: str, request: Request) -> Response:
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, f"There is no /{path}.")
        if not (static / "index.html").is_file():
            return HTMLResponse(_MISSING, 503)
        response = await files.get_response(path or "index.html", request.scope)
        # The build puts a hash of the contents in the names under assets/; everything else may change.
        response.headers["cache-control"] = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
        return response

    app.add_middleware(BodyLimit)
    app.add_middleware(Guard)       # the outermost: added last
    return app
