"""SimTransport: an in-process fake flight computer behind the Transport API.

Runs ember_gs_sim.model in a background thread: TELEM_FAST at the commanded
rate, TELEM_STATUS at 1 Hz, and full Ack semantics for every command.
"""

from __future__ import annotations

import queue
import threading
import time

from ember_proto import messages as m
from ember_proto.framing import FrameParser, encode_frame

from ember_gs_sim.model import SimFlightModel

from .transport import Transport


class SimTransport(Transport):
    def __init__(self, time_scale: float = 1.0) -> None:
        self.model = SimFlightModel()
        self._time_scale = time_scale
        self._rx: queue.Queue[bytes] = queue.Queue()
        self._parser = FrameParser()
        self._lock = threading.Lock()  # guards model + scheduled replies
        self._scheduled: list[tuple[float, object]] = []  # (due monotonic, msg)
        self._running = True
        self._thread = threading.Thread(target=self._run, name="sim-model", daemon=True)
        self._thread.start()

    # -- Transport API --------------------------------------------------------

    def read(self) -> bytes:
        try:
            return self._rx.get(timeout=0.02)
        except queue.Empty:
            return b""

    def write(self, data: bytes) -> None:
        for frame in self._parser.feed(data):
            msg = m.try_decode(frame.type, frame.payload)
            now = time.monotonic()
            with self._lock:
                if msg is None:
                    # Unknown/undecodable command: NACK it like firmware would.
                    self._scheduled.append(
                        (now, m.Ack(cmd=frame.type, status=int(m.AckStatus.UNKNOWN_CMD))))
                    continue
                for delay, reply in self.model.handle_command(msg):
                    self._scheduled.append((now + delay, reply))

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)

    @property
    def description(self) -> str:
        return "simulator"

    # -- model thread ----------------------------------------------------------

    def _emit(self, msg) -> None:
        self._rx.put(encode_frame(int(type(msg).TYPE), msg.pack()))

    def _run(self) -> None:
        dt = 0.005
        next_fast = time.monotonic()
        next_status = time.monotonic()
        last = time.monotonic()
        while self._running:
            time.sleep(dt)
            now = time.monotonic()
            with self._lock:
                self.model.step((now - last) * self._time_scale)
                last = now

                if now >= next_fast:
                    self._emit(self.model.telem_fast())
                    self._emit(self.model.telem_imu())  # same cadence as TELEM_FAST
                    period = 1.0 / max(1, self.model.telem_hz)
                    next_fast = max(next_fast + period, now - period)
                if now >= next_status:
                    self._emit(self.model.telem_status())
                    next_status = now + 1.0

                due = [x for x in self._scheduled if x[0] <= now]
                if due:
                    self._scheduled = [x for x in self._scheduled if x[0] > now]
                    for _, reply in sorted(due, key=lambda x: x[0]):
                        self._emit(reply)
