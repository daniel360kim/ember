"""MessageBus: fans decoded messages out to per-type Qt signals.

Lives in the main thread; LinkWorker's queued signal delivery guarantees
handlers run on the main thread.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ember_proto import messages as m


class MessageBus(QObject):
    telem_fast = Signal(object)     # m.TelemFast
    telem_status = Signal(object)   # m.TelemStatus
    telem_imu = Signal(object)      # m.TelemImu
    ack = Signal(object)            # m.Ack
    pid_gains = Signal(object)      # m.PidGains
    log_info = Signal(object)       # m.LogInfo
    log_chunk = Signal(object)      # m.LogChunk
    log_end = Signal(object)        # m.LogEnd
    test_result = Signal(object)    # m.TestResult
    any_message = Signal(object)

    _MAP = {
        m.TelemFast: "telem_fast",
        m.TelemStatus: "telem_status",
        m.TelemImu: "telem_imu",
        m.Ack: "ack",
        m.PidGains: "pid_gains",
        m.LogInfo: "log_info",
        m.LogChunk: "log_chunk",
        m.LogEnd: "log_end",
        m.TestResult: "test_result",
    }

    def dispatch(self, msg: object) -> None:
        """Slot for LinkWorker.message_received."""
        name = self._MAP.get(type(msg))
        if name is not None:
            getattr(self, name).emit(msg)
        self.any_message.emit(msg)
