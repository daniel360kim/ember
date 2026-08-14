"""LinkWorker: QThread that owns the transport and the frame parser.

Emits Qt signals into the main thread for every frame/message, and
auto-reconnects serial transports with exponential backoff.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

from PySide6.QtCore import QThread, Signal

from ember_proto.framing import Frame, FrameParser
from ember_proto.messages import try_decode

from .transport import Transport, TransportError


class LinkWorker(QThread):
    """Reads the transport, parses frames, emits signals.

    frame_received(bytes raw, object msg_or_None) fires for every valid frame;
    message_received(object) only when the payload decoded into a known
    message. sent(bytes, object) mirrors outgoing traffic for the inspector.
    """

    frame_received = Signal(bytes, object)   # raw frame bytes, decoded msg or None
    message_received = Signal(object)        # decoded message dataclass
    sent = Signal(bytes, object)             # raw frame bytes, message (outgoing)
    link_error = Signal(str)
    link_up = Signal(str)                    # transport description
    link_down = Signal()

    RECONNECT_BACKOFF = (0.5, 1.0, 2.0, 4.0, 8.0)

    def __init__(self, transport: Transport,
                 transport_factory: Optional[Callable[[], Transport]] = None) -> None:
        """`transport_factory` (serial only) enables auto-reconnect: called to
        build a replacement transport after a TransportError."""
        super().__init__()
        self._transport: Optional[Transport] = transport
        self._factory = transport_factory
        self.parser = FrameParser()
        self._running = True
        self.frames_received = 0
        self.last_frame_time = 0.0

    # -- API (any thread) ---------------------------------------------------

    def send_frame(self, raw: bytes, msg: object = None) -> None:
        transport = self._transport
        if transport is None:
            self.link_error.emit("send while disconnected")
            return
        try:
            transport.write(raw)
        except TransportError as e:
            self.link_error.emit(str(e))
        else:
            self.sent.emit(raw, msg)

    def stop(self) -> None:
        self._running = False
        self.wait(2000)

    # -- Thread body ---------------------------------------------------------

    def run(self) -> None:  # pragma: no cover - thread loop, exercised via app
        backoff_i = 0
        if self._transport is not None:
            self.link_up.emit(self._transport.description)
        while self._running:
            transport = self._transport
            if transport is None:
                if self._factory is None:
                    break
                delay = self.RECONNECT_BACKOFF[min(backoff_i, len(self.RECONNECT_BACKOFF) - 1)]
                backoff_i += 1
                end = time.monotonic() + delay
                while self._running and time.monotonic() < end:
                    time.sleep(0.05)
                if not self._running:
                    break
                try:
                    self._transport = self._factory()
                    self.parser.reset()
                    self.link_up.emit(self._transport.description)
                    backoff_i = 0
                except TransportError as e:
                    self.link_error.emit(f"reconnect failed: {e}")
                continue
            try:
                data = transport.read()
            except TransportError as e:
                self.link_error.emit(str(e))
                transport.close()
                self._transport = None
                self.link_down.emit()
                continue
            if not data:
                time.sleep(0.002)
                continue
            for frame in self.parser.feed(data):
                self.frames_received += 1
                self.last_frame_time = time.monotonic()
                msg = try_decode(frame.type, frame.payload)
                self.frame_received.emit(frame.raw, msg)
                if msg is not None:
                    self.message_received.emit(msg)
        if self._transport is not None:
            self._transport.close()
            self._transport = None
            self.link_down.emit()
