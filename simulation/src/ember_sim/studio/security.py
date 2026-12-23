"""Who may talk to the server.

The Studio runs programs and reads files for whoever can reach it, so two things have to be
kept out. Web pages the user happens to visit: their requests carry a foreign ``Origin``, or
a foreign ``Host`` when the page's own domain has been pointed at 127.0.0.1 (DNS rebinding).
And other people, once the user chose to listen on the network: they need the access token.
"""

from __future__ import annotations

import re
import secrets

from starlette.datastructures import URL
from starlette.exceptions import HTTPException
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

COOKIE = "ember_studio_token"
MAX_BODY = 256 * 1024 * 1024  # bytes; large STEP assemblies are around 100 MB

# Any port is fine: an SSH tunnel to a remote workstation serves the Studio on another one, and
# a web page cannot make the browser send a loopback name for its own address.
_LOOPBACK = re.compile(r"(?i)(localhost|127(\.\d{1,3}){3}|\[::1\])(:\d+)?")


class Guard:
    """Rejects requests from other web pages and, when ``token`` is set, from strangers.

    Without a token only loopback addresses are served. With one, any host name is accepted,
    because the token already keeps a rebound domain out.
    """

    def __init__(self, app: ASGIApp, token: str | None = None):
        self.app, self.token = app, token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        connection = HTTPConnection(scope)
        if reason := self._foreign(connection):
            return await _refuse(scope, receive, send, JSONResponse({"detail": reason}, 403))
        if self.token is not None:
            by_link = _same(connection.query_params.get("token"), self.token)
            if not by_link and not _same(connection.cookies.get(COOKIE), self.token):
                text = "Open the address that 'ember studio' printed; it contains the access token."
                return await _refuse(scope, receive, send, PlainTextResponse(text, 401))
            if by_link and scope["type"] == "http" and not scope["path"].startswith("/api/"):
                return await _remember(connection.url, self.token)(scope, receive, send)

        async def send_guarded(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), (b"x-content-type-options", b"nosniff")]
            await send(message)

        await self.app(scope, receive, send_guarded)

    def _foreign(self, connection: HTTPConnection) -> str | None:
        host = connection.headers.get("host", "")
        if self.token is None and not _LOOPBACK.fullmatch(host):
            return f"this server does not answer to the host name {host!r}"
        origin = connection.headers.get("origin")
        if origin is not None and origin.lower() not in (f"http://{host}".lower(), f"https://{host}".lower()):
            return f"requests from {origin} are not accepted"
        # <img> and <script> tags on other pages send no Origin, but browsers say where they come from.
        site, mode = connection.headers.get("sec-fetch-site"), connection.headers.get("sec-fetch-mode")
        if site in ("cross-site", "same-site") and mode != "navigate":
            return "requests from other web pages are not accepted"
        return None


def _same(given: str | None, token: str) -> bool:
    return given is not None and secrets.compare_digest(given.encode(), token.encode())


async def _refuse(scope: Scope, receive: Receive, send: Send, response: Response) -> None:
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1008})  # before accepting: the handshake gets a 403
    else:
        await response(scope, receive, send)


def _remember(url: URL, token: str) -> Response:
    """Move the token from the address bar into a cookie."""
    response = RedirectResponse(url.remove_query_params("token"), 303)
    response.set_cookie(COOKIE, token, httponly=True, samesite="lax")
    return response


class BodyLimit:
    """Refuses request bodies above ``limit`` bytes, announced or not."""

    def __init__(self, app: ASGIApp, limit: int = MAX_BODY):
        self.app, self.limit = app, limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        text = f"the request is larger than {self.limit // 1024**2} MB"
        announced = HTTPConnection(scope).headers.get("content-length", "")
        if announced.isdecimal() and int(announced) > self.limit:
            return await JSONResponse({"detail": text}, 413)(scope, receive, send)
        received = 0

        async def receive_limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.limit:
                raise HTTPException(413, text)  # FastAPI passes this on while it reads the body
            return message

        await self.app(scope, receive_limited, send)
