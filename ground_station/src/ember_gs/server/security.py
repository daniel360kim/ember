"""Who may talk to the server.

It can arm a rocket, so web pages that the operator happens to have open must not reach it. Their requests carry a
foreign ``Origin``, or a foreign ``Host`` when the page's own domain has been pointed at 127.0.0.1 (DNS rebinding).
The server listens on this computer only. This is the guard of Ember Studio without its access token.
"""

from __future__ import annotations

import re

from starlette.exceptions import HTTPException
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY = 128 * 1024 * 1024    # bytes; a log on the card is up to 64 MB

_LOOPBACK = re.compile(r"(?i)(localhost|127(\.\d{1,3}){3}|\[::1\])(:\d+)?")


class Guard:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        if reason := _foreign(HTTPConnection(scope)):
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})    # before accepting: the handshake gets a 403
            return await JSONResponse({"detail": reason}, 403)(scope, receive, send)

        async def send_guarded(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), (b"x-content-type-options", b"nosniff"), (b"content-security-policy", b"frame-ancestors 'none'")]
            await send(message)

        await self.app(scope, receive, send_guarded)


def _foreign(connection: HTTPConnection) -> str | None:
    host = connection.headers.get("host", "")
    if not _LOOPBACK.fullmatch(host):
        return f"this server does not answer to the host name {host!r}"
    origin = connection.headers.get("origin")
    if origin is not None and origin.lower() != f"http://{host}".lower():
        return f"requests from {origin} are not accepted"
    # <img> and <script> tags on other pages send no Origin, but browsers say where they come from.
    site, mode = connection.headers.get("sec-fetch-site"), connection.headers.get("sec-fetch-mode")
    if site in ("cross-site", "same-site") and mode != "navigate":
        return "requests from other web pages are not accepted"
    return None


class BodyLimit:
    """Refuses request bodies above ``limit`` bytes, announced or not."""

    def __init__(self, app: ASGIApp, limit: int = MAX_BODY) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        text = f"The file is larger than {self.limit // 1024**2} MB."
        announced = HTTPConnection(scope).headers.get("content-length", "")
        if announced.isdecimal() and int(announced) > self.limit:
            return await JSONResponse({"detail": text}, 413)(scope, receive, send)
        received = 0

        async def receive_limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.limit:
                raise HTTPException(413, text)
            return message

        await self.app(scope, receive_limited, send)
