"""The connection: a thread that reads the transport, and opens it again when it has gone."""

from __future__ import annotations

import threading
from typing import Callable

from ember_proto.framing import Frame, FrameParser

from .transport import Transport, TransportError

#: s between attempts to open the port again. A board that is being flashed is away for a few seconds.
RETRY = (0.3, 0.5, 1.0, 1.0, 2.0)


class Link:
    def __init__(self, transport: Transport, reopen: Callable[[], Transport] | None, frames: Callable[[list[Frame]], None],
                 changed: Callable[[bool, str | None], None]) -> None:
        """
        Args:
            transport: open already, so that whoever connects learns at once why it cannot be done.
            reopen: makes a new one after the first has gone; none for what cannot come back.
            frames: called from the thread of the link with everything that arrived.
            changed: called with whether the port is open, and why not.
        """
        self.transport: Transport | None = transport
        self.parser = FrameParser()
        self._reopen, self._frames, self._changed = reopen, frames, changed
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="link", daemon=True)
        self._thread.start()

    def write(self, data: bytes) -> None:
        transport = self.transport
        if transport is None:
            raise TransportError("The connection is lost")
        transport.write(data)

    def close(self) -> None:
        self._stop.set()
        if threading.current_thread() is not self._thread:
            self._thread.join(3.0)

    def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            transport = self.transport
            if transport is None:
                if self._stop.wait(RETRY[min(attempt, len(RETRY) - 1)]):
                    break
                attempt += 1
                try:
                    transport = self._reopen()
                except TransportError as e:
                    self._changed(False, str(e))
                    continue
                self.parser.reset()
                self.transport, attempt = transport, 0
                self._changed(True, None)
            try:
                data = transport.read()
            except TransportError as e:
                transport.close()
                self.transport = None
                self._changed(False, str(e))
                if self._reopen is None:
                    break
                continue
            if data and (frames := self.parser.feed(data)):
                self._frames(frames)
        if self.transport is not None:
            self.transport.close()
            self.transport = None
