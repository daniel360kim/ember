"""Serves the built web application."""

from __future__ import annotations

from pathlib import Path

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import HTMLResponse, Response
from starlette.staticfiles import StaticFiles

STATIC = Path(__file__).parent / "static"

_MISSING = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Ember Studio</title>
<style>body { font: 16px/1.5 system-ui, sans-serif; max-width: 40rem; margin: 15vh auto; padding: 0 1rem }</style>
<h1>The web application has not been built</h1>
<p>The server is running, but there are no pages to show. Build them once with Node 20 or newer:</p>
<pre>cd simulation/web
npm install
npm run build</pre>
<p>and reload this page. A released package comes with the pages included.</p>
</html>
"""


def add_front_end(app: Starlette, directory: Path = STATIC) -> None:
    """Answer every path that is not an API call. Must be added after the API routes."""
    files = StaticFiles(directory=directory, check_dir=False)

    async def page(request: Request) -> Response:
        path = request.path_params["path"]
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, f"there is no /{path}")
        if not (directory / "index.html").is_file():
            return HTMLResponse(_MISSING, 503)
        try:
            response = await files.get_response(path or "index.html", request.scope)
        except HTTPException as e:
            # A page of the client-side router, unless a script or an image is missing.
            if e.status_code != 404 or "text/html" not in request.headers.get("accept", ""):
                raise
            response = await files.get_response("index.html", request.scope)
        # The build puts a hash of the contents in the names under assets/; everything else may change.
        response.headers["cache-control"] = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
        response.headers["content-security-policy"] = "frame-ancestors 'self'"  # nobody else may put the Studio in a frame
        return response

    app.add_route("/{path:path}", page, methods=["GET"])
