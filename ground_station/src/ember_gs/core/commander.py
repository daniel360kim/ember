"""Commander: builds and sends commands, tracks pending acks with retry.

Safety: arm() requires confirmed=True — the typed-confirmation dialog in the
UI is the only place that sets it. An unconfirmed arm raises.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field as dc_field
from typing import Optional

from PySide6.QtCore import QObject, QTimer, Signal

from ember_proto import messages as m
from ember_proto.framing import encode_frame


class UnconfirmedArmError(RuntimeError):
    """arm()/deploy_test() called without the confirmation flag."""


@dataclass
class _Pending:
    cmd_type: int
    raw: bytes
    msg: object
    deadline: float
    retries_left: int
    sent_at: float = dc_field(default_factory=time.monotonic)


class Commander(QObject):
    ACK_TIMEOUT_S = 0.5
    MAX_RETRIES = 2

    # Stateful commands are never auto-retried: if the event loop stalls, the
    # first send's ack arrives late, the timeout would retransmit, and the
    # firmware would receive the command TWICE. A duplicate ARM / DEPLOY_TEST /
    # TEST_RUN then NACKs (WRONG_STATE / BUSY) and the GUI would surface a
    # failure even though the first send worked. Timeouts on these are
    # surfaced to the operator instead. DISARM stays retryable: it is
    # idempotent and the safe direction — we want it to get through.
    NO_RETRY_TYPES = frozenset({
        int(m.MsgType.CMD_ARM),
        int(m.MsgType.CMD_DEPLOY_TEST),
        int(m.MsgType.CMD_TEST_RUN),
    })

    ack_received = Signal(int, int)     # cmd type, AckStatus
    command_timeout = Signal(int)       # cmd type (after all retries)
    ping_rtt = Signal(float)            # seconds

    def __init__(self, link) -> None:
        super().__init__()
        self._link = link
        self._pending: dict[int, _Pending] = {}  # cmd type -> pending entry
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._check_timeouts)
        self._timer.start()

    # -- generic send --------------------------------------------------------

    def send(self, msg) -> None:
        """Send a command message and track its ack."""
        cmd_type = int(type(msg).TYPE)
        raw = encode_frame(cmd_type, msg.pack())
        self._pending[cmd_type] = _Pending(
            cmd_type=cmd_type,
            raw=raw,
            msg=msg,
            deadline=time.monotonic() + self.ACK_TIMEOUT_S,
            retries_left=0 if cmd_type in self.NO_RETRY_TYPES else self.MAX_RETRIES,
        )
        self._link.send_frame(raw, msg)

    def send_untracked(self, msg) -> None:
        """Fire-and-forget send: no pending entry, no retry, no timeout signal.
        For high-rate live-drag jogs where a lost frame is immediately
        superseded by the next one."""
        raw = encode_frame(int(type(msg).TYPE), msg.pack())
        self._link.send_frame(raw, msg)

    # -- specific commands ---------------------------------------------------

    def ping(self) -> None:
        self.send(m.CmdPing())

    def arm(self, *, confirmed: bool = False) -> None:
        """Arm the vehicle. The caller must have taken the operator through the
        typed-confirmation dialog; calling without confirmed=True raises."""
        if not confirmed:
            raise UnconfirmedArmError("arm() requires typed operator confirmation")
        self.send(m.CmdArm(magic=m.ARM_MAGIC))

    def disarm(self) -> None:
        self.send(m.CmdDisarm())

    def deploy_test(self, *, confirmed: bool = False) -> None:
        if not confirmed:
            raise UnconfirmedArmError("deploy_test() requires typed operator confirmation")
        self.send(m.CmdDeployTest(magic=m.DEPLOY_MAGIC))

    def status_req(self) -> None:
        self.send(m.CmdStatusReq())

    def pid_set(self, axis: int, kp: float, ki: float, kd: float) -> None:
        self.send(m.CmdPidSet(axis=axis, kp=kp, ki=ki, kd=kd))

    def pid_get(self, axis: int) -> None:
        self.send(m.CmdPidGet(axis=axis))

    def servo_test(self, servo: int, angle_cdeg: int) -> None:
        self.send(m.CmdServoTest(servo=servo, angle_cdeg=angle_cdeg))

    def gimbal_jog(self, x_cdeg: int, y_cdeg: int) -> None:
        self.send(m.CmdGimbalJog(x_cdeg=x_cdeg, y_cdeg=y_cdeg))

    def alt_zero(self) -> None:
        self.send(m.CmdAltZero())

    def telem_rate(self, hz: int) -> None:
        self.send(m.CmdTelemRate(hz=hz))

    def log_list(self) -> None:
        self.send(m.CmdLogList())

    def log_read(self, index: int) -> None:
        self.send(m.CmdLogRead(index=index))

    def test_run(self, test_id: int) -> None:
        self.send(m.CmdTestRun(test_id=test_id))

    def test_list(self) -> None:
        self.send(m.CmdTestList())

    # -- ack handling --------------------------------------------------------

    def on_ack(self, ack: m.Ack) -> None:
        """Slot for MessageBus.ack."""
        pending: Optional[_Pending] = self._pending.pop(ack.cmd, None)
        if pending is not None and ack.cmd == int(m.MsgType.CMD_PING):
            self.ping_rtt.emit(time.monotonic() - pending.sent_at)
        self.ack_received.emit(ack.cmd, ack.status)

    def _check_timeouts(self) -> None:
        now = time.monotonic()
        for cmd_type, pending in list(self._pending.items()):
            if now < pending.deadline:
                continue
            if pending.retries_left > 0:
                pending.retries_left -= 1
                pending.deadline = now + self.ACK_TIMEOUT_S
                pending.sent_at = now
                self._link.send_frame(pending.raw, pending.msg)
            else:
                del self._pending[cmd_type]
                self.command_timeout.emit(cmd_type)
