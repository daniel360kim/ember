"""The live feed: what has changed, to every page that is open. ``types.ts`` has the messages."""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any, Iterator

from starlette.websockets import WebSocket, WebSocketDisconnect

from ..assistant.chat import Assistant
from ..core.commander import Refused
from ..core.rules import refusals
from ..core.station import Station
from ..core.transport import TransportError
from .emb1 import table

PERIOD = 0.04           # s between two looks for news
STATE_EVERY = 3         # looks between two looks at the state
_MOST_ROWS = 20_000     # in one message


class Feed:
    """What one page has been told so far."""

    def __init__(self, station: Station, assistant: Assistant) -> None:
        self.station, self.assistant = station, assistant
        self.frames = False         # whether the page wants raw frames
        self._session: int | None = None
        self._state: dict[str, Any] = {}
        self._places = {"fast": 0, "slow": 0}
        self._event = self._frame = self._said = -1
        self._looks = 0

    def news(self) -> Iterator[str | bytes]:
        """In order: a new session, the state, its rows, then the logs."""
        station = self.station
        fresh = []
        with station.changed:
            session = station.session
            if session != self._session:
                self._session, self._places = session, {"fast": 0, "slow": 0}
                fresh.append({"type": "session", "session": session, "started": station.started.isoformat()})
            if fresh or self._looks % STATE_EVERY == 0:
                state = station.view()
                changed = {key: value for key, value in state.items() if key not in self._state or self._state[key] != value}
                self._state = state
                if changed:
                    fresh.append({"type": "state", "state": changed})
            rows = []
            for name, source in (("fast", station.board.fast), ("slow", station.board.slow)):
                while self._places[name] < source.end:
                    self._places[name], columns = source.since(self._places[name], _MOST_ROWS)
                    rows.append((name, columns))
            if events := station.events_since(self._event):
                self._event = events[-1]["n"]
        self._looks += 1
        yield from map(text, fresh)
        for name, columns in rows:
            yield table({"table": name, "session": session}, columns)
        if events:
            yield text({"type": "events", "rows": events})
        if self.frames:
            self._frame, frames = station.frames_since(self._frame)
            if frames:
                yield text({"type": "frames", "rows": frames})
        self._said, said = self.assistant.since(self._said)
        for event in said:
            yield text({"type": "assistant", "event": event})


async def serve(socket: WebSocket, station: Station, assistant: Assistant) -> None:
    await socket.accept()
    feed = Feed(station, assistant)
    with station.changed:
        station.viewers += 1
    talk = asyncio.create_task(_talk(socket, feed))
    try:
        await _listen(socket, feed)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        talk.cancel()
        with station.changed:
            station.viewers -= 1


async def _talk(socket: WebSocket, feed: Feed) -> None:
    try:
        while True:
            for message in feed.news():
                await (socket.send_text(message) if isinstance(message, str) else socket.send_bytes(message))
            await asyncio.sleep(PERIOD)
    except (WebSocketDisconnect, RuntimeError):
        pass    # the page has gone; _listen notices too


async def _listen(socket: WebSocket, feed: Feed) -> None:
    while True:
        try:
            request = json.loads(await socket.receive_text())
        except ValueError:
            continue
        match request:
            case {"frames": bool(wanted)}:
                feed.frames = wanted
            case {"jog": [x, y]}:
                await asyncio.to_thread(_jog, feed.station, x, y)


def _jog(station: Station, x: Any, y: Any) -> None:
    """While somebody drags the nozzle. The command at the end of the drag says why it does not move."""
    try:
        with station.changed:
            if refusals(station)["jog"] is None:
                station.servos.jog_live(x, y)
    except (Refused, TransportError):
        pass


def text(document: Any) -> str:
    try:
        return json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError:      # a number that is none, which JSON does not have
        return json.dumps(_finite(document), ensure_ascii=False, separators=(",", ":"))


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(v) for key, v in value.items()}
    return [_finite(v) for v in value] if isinstance(value, (list, tuple)) else value
