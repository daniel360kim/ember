"""End-to-end functional sweep: every user-facing function against SimTransport.

Runs headless (offscreen QPA), no pytest-qt: tests drive widgets/methods
directly and pump the event loop with bounded waits.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from ember_proto import messages as m
from ember_gs.core.commander import Commander, UnconfirmedArmError
from ember_gs.core.replay_transport import ReplayTransport
from ember_gs.core.sim_transport import SimTransport
from ember_gs.core.transport import Transport

# ---------------------------------------------------------------------------
# helpers


def pump(seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.005)


def wait_until(cond, timeout: float = 5.0, what: str = "condition") -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if cond():
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out after {timeout}s waiting for {what}")


class Collector:
    """Taps the message bus; remembers everything it saw."""

    def __init__(self, bus) -> None:
        self._bus = bus
        self.fast: list = []
        self.status: list = []
        self.acks: list = []
        bus.telem_fast.connect(self._on_fast)
        bus.telem_status.connect(self._on_status)
        bus.ack.connect(self._on_ack)

    def _on_fast(self, msg) -> None:
        self.fast.append(msg)

    def _on_status(self, msg) -> None:
        self.status.append(msg)

    def _on_ack(self, msg) -> None:
        self.acks.append(msg)

    def state(self) -> int | None:
        return self.fast[-1].state if self.fast else None

    def close(self) -> None:
        self._bus.telem_fast.disconnect(self._on_fast)
        self._bus.telem_status.disconnect(self._on_status)
        self._bus.ack.disconnect(self._on_ack)


class DelayedTransport(Transport):
    """Wraps SimTransport, delaying everything it emits by `delay` seconds —
    simulates a stalled GUI where acks arrive after the retry timeout."""

    def __init__(self, inner: Transport, delay: float) -> None:
        self._inner = inner
        self._delay = delay
        self._held: list[tuple[float, bytes]] = []

    def read(self) -> bytes:
        data = self._inner.read()
        now = time.monotonic()
        if data:
            self._held.append((now + self._delay, data))
        out = b""
        while self._held and self._held[0][0] <= now:
            out += self._held.pop(0)[1]
        return out

    def write(self, data: bytes) -> None:
        self._inner.write(data)

    def close(self) -> None:
        self._inner.close()

    @property
    def description(self) -> str:
        return "delayed-sim"


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    from ember_gs.ui import theme
    from ember_gs.ui.main_window import MainWindow

    theme.apply(app)
    w = MainWindow(restore_geometry=False)
    w.resize(1600, 950)
    w.show()
    pump(0.2)
    yield w
    w.disconnect_transport()
    w.close()
    pump(0.1)


@contextmanager
def sim_session(win):
    transport = SimTransport()
    win.connect_transport(transport)
    collector = Collector(win.bus)
    try:
        wait_until(lambda: collector.fast, what="first telemetry")
        yield transport, collector
    finally:
        collector.close()
        win.disconnect_transport()
        pump(0.05)


def ack_text(win) -> str:
    return win.command_panel.ack_label.text()


# ---------------------------------------------------------------------------
# connect bar


def test_connect_bar_modes_and_connect_disconnect(win) -> None:
    bar = win.connect_bar
    # Serial mode shows port/baud controls; Sim and Replay hide them.
    bar.mode.set_current_index(0)
    bar._mode_changed(0)
    pump(0.05)
    assert bar.port.isVisible() and bar.baud.isVisible() and bar.refresh_btn.isVisible()
    bar.mode.set_current_index(1)
    bar._mode_changed(1)
    pump(0.05)
    assert not bar.port.isVisible() and not bar.baud.isVisible()

    # Connect through the bar's own toggle path (SIM mode).
    bar._toggle()
    assert win.link is not None and win.commander is not None
    assert bar.connect_btn.text() == "Disconnect"
    # SegmentedControl.setEnabled disables its child buttons, not itself.
    assert not any(b.isEnabled() for b in bar.mode.buttons)
    wait_until(lambda: win.link.frames_received > 0, what="frames from sim")
    wait_until(lambda: bar.link_lbl.text() == "LINK UP", timeout=3.0,
               what="LINK UP status")

    bar._toggle()
    assert win.link is None and win.commander is None
    assert bar.connect_btn.text() == "Connect"
    assert all(b.isEnabled() for b in bar.mode.buttons)
    pump(0.05)


# ---------------------------------------------------------------------------
# basic commands


def test_ping_status_and_rate(win) -> None:
    with sim_session(win) as (transport, col):
        assert win.command_panel.rtt_label.text() == "— ms"
        win.commander.ping()
        wait_until(lambda: win.command_panel.rtt_label.text().endswith("ms")
                   and win.command_panel.rtt_label.text() != "— ms",
                   what="ping RTT label")

        n_status = len(col.status)
        win.command_panel._cmd("status_req")
        wait_until(lambda: ack_text(win) == "CMD_STATUS_REQ: OK",
                   what="status_req ack")
        wait_until(lambda: len(col.status) > n_status, what="TelemStatus reply")

        win.command_panel.rate_slider.setValue(25)
        win.command_panel._cmd("telem_rate", win.command_panel.rate_slider.value())
        wait_until(lambda: ack_text(win) == "CMD_TELEM_RATE: OK",
                   what="telem_rate ack")
        assert transport.model.telem_hz == 25


# ---------------------------------------------------------------------------
# arm / disarm / deploy


def test_arm_jog_wrong_state_disarm(win) -> None:
    with sim_session(win) as (transport, col):
        with pytest.raises(UnconfirmedArmError):
            win.commander.arm()

        win.commander.arm(confirmed=True)
        wait_until(lambda: col.state() == int(m.FlightState.ARMED),
                   what="ARMED in telemetry")
        # State panel hero renders from its 10 Hz timer.
        wait_until(lambda: win.state_panel.state_label.text() == "ARMED",
                   timeout=2.0, what="state panel ARMED")
        assert win.state_panel.armed_badge.text() == "ARMED"

        # Ground-test command while armed must NACK WRONG_STATE.
        win.commander.gimbal_jog(100, 100)
        wait_until(lambda: ack_text(win) == "CMD_GIMBAL_JOG: WRONG_STATE",
                   what="jog WRONG_STATE ack")

        win.commander.disarm()
        wait_until(lambda: col.state() == int(m.FlightState.IDLE),
                   what="back to IDLE")
        wait_until(lambda: win.state_panel.armed_badge.text() == "DISARMED",
                   timeout=2.0, what="DISARMED badge")


def test_deploy_test_ack_and_wrong_state(win) -> None:
    with sim_session(win) as (transport, col):
        with pytest.raises(UnconfirmedArmError):
            win.commander.deploy_test()

        win.commander.deploy_test(confirmed=True)
        wait_until(lambda: ack_text(win) == "CMD_DEPLOY_TEST: OK",
                   what="deploy test ack")
        assert transport.model.deployed is True
        # Self-test panel's deploy row mirrors the ack.
        wait_until(lambda: win.selftest_panel.deploy_result.text() == "OK",
                   what="deploy row OK")

        # NACK path: refused while not IDLE.
        win.commander.arm(confirmed=True)
        wait_until(lambda: col.state() == int(m.FlightState.ARMED),
                   what="ARMED")
        win.commander.deploy_test(confirmed=True)
        wait_until(lambda: "WRONG_STATE" in win.selftest_panel.deploy_result.text(),
                   what="deploy row REFUSED")
        assert "REFUSED" in win.selftest_panel.deploy_result.text()
        win.commander.disarm()
        wait_until(lambda: col.state() == int(m.FlightState.IDLE), what="IDLE")


# ---------------------------------------------------------------------------
# PID


def test_pid_read_apply_roundtrip(win) -> None:
    with sim_session(win) as (transport, _col):
        panel = win.pid_panel
        panel._read()
        wait_until(lambda: abs(panel.spins["kp"].value() - 4.0) < 1e-6,
                   what="PID readback into spinboxes")
        assert abs(panel.spins["ki"].value() - 0.5) < 1e-6
        assert abs(panel.spins["kd"].value() - 1.25) < 1e-6

        panel.spins["kp"].setValue(5.5)
        panel._apply()
        wait_until(lambda: panel.status.text() == "applied and verified",
                   what="apply + readback verify")
        assert transport.model.pid[0] == [5.5, 0.5, 1.25]


# ---------------------------------------------------------------------------
# servo test, gimbal jog, alt zero


def _ok_ack(col, cmd_type: int, since: int) -> bool:
    """True once an OK ack for cmd_type arrived after index `since`.

    Waits on the Collector rather than the shared ack label, which any later
    ack can overwrite between polls (the source of a long-standing flake)."""
    return any(a.cmd == cmd_type and a.status == 0 for a in col.acks[since:])


def test_servo_jog_altzero_and_scope_marker(win) -> None:
    with sim_session(win) as (transport, col):
        tools = win.tools_panel
        wait_until(lambda: tools.servo_send.isEnabled(), what="ground enables")

        tools.servo_sel.setCurrentIndex(1)  # gimbal X
        tools.servo_slider.setValue(250)
        mark = len(col.acks)
        tools._servo_test()
        wait_until(lambda: _ok_ack(col, int(m.MsgType.CMD_SERVO_TEST), mark),
                   what="servo test ack")
        assert transport.model.gimbal_cmd_x == pytest.approx(2.5)
        # Charts-area scope shows the commanded marker.
        assert win.charts.scope._cmd == pytest.approx((2.5, 0.0))

        # Scope-release jog path (tracked send, same as the mouse handler).
        mark = len(col.acks)
        tools._scope_jog(1.5, -2.0)
        wait_until(lambda: _ok_ack(col, int(m.MsgType.CMD_GIMBAL_JOG), mark),
                   what="jog ack")
        assert transport.model.gimbal_cmd_x == pytest.approx(1.5)
        assert transport.model.gimbal_cmd_y == pytest.approx(-2.0)
        assert win.charts.scope._cmd == pytest.approx((1.5, -2.0))
        # Actual marker follows telemetry toward the commanded deflection.
        wait_until(lambda: win.charts.scope._actual[0] > 0.5, timeout=8.0,
                   what="scope actual tracks command")

        tools._center()
        wait_until(lambda: win.charts.scope._cmd == pytest.approx((0.0, 0.0)),
                   what="center jog")

        mark = len(col.acks)
        tools._alt_zero()
        wait_until(lambda: _ok_ack(col, int(m.MsgType.CMD_ALT_ZERO), mark),
                   what="alt zero ack")


# ---------------------------------------------------------------------------
# self tests


def test_selftest_pane(win) -> None:
    with sim_session(win) as (_transport, _col):
        panel = win.selftest_panel

        def verdict(tid: int) -> str:
            item = panel.table.item(panel._rows[tid], 1)
            return item.text() if item else ""

        # Auto-list on connect populates all 11 rows.
        wait_until(lambda: panel.table.rowCount() == 11, what="11 test rows")

        # Instant test: verdict lands directly.
        panel._run(0)
        wait_until(lambda: verdict(0) == "PASS", what="instant test PASS")
        # Complete = verdict AND trailing ack (the device is busy until then).
        wait_until(lambda: panel._active is None, what="instant test complete")

        # Phased test: RUNNING chip first, then the final verdict.
        panel._run(5)
        wait_until(lambda: verdict(5).startswith("RUNNING"),
                   what="phased test RUNNING")
        wait_until(lambda: verdict(5) == "PASS", timeout=5.0,
                   what="phased test final PASS")

        # Run All with skip-actuators (post-dialog path).
        panel._run_ids(sorted(panel._rows), skip_actuators=True)
        for tid in (8, 9, 10):
            assert verdict(tid) == "SKIPPED"
        wait_until(lambda: panel._active is None and not panel._queue,
                   timeout=20.0, what="run-all completion")
        assert verdict(3) == "FAIL"  # radio init fails in the sim
        for tid in (0, 1, 2, 4, 5, 6, 7):
            assert verdict(tid) == "PASS", f"test {tid}: {verdict(tid)}"


# ---------------------------------------------------------------------------
# logs


def test_log_list_and_download(win) -> None:
    with sim_session(win) as (transport, _col):
        panel = win.logs_panel
        panel._list()
        wait_until(lambda: panel.table.rowCount() == 3, what="3 log rows")
        assert panel.table.item(1, 1).text() == "flight002.bin"

        panel.table.selectRow(1)
        panel._download()
        wait_until(lambda: "CRC OK" in panel.status.text(), timeout=10.0,
                   what="download CRC OK")
        assert panel.save_btn.isEnabled()
        assert panel._last_data == transport.model.logs[1].data
        assert panel.progress.value() == 100


# ---------------------------------------------------------------------------
# recorder + replay


def test_recorder_and_replay(win, tmp_path) -> None:
    path = tmp_path / "session.embr"
    with sim_session(win) as (_transport, _col):
        rec = win.tools_panel.recorder
        rec.start(path)
        # Record for a fixed duration: the first frames after connect are the
        # self-test auto-list burst (TEST_RESULT), telemetry ticks in at 10 Hz.
        pump(0.8)
        rec.stop()
        assert rec.frames_written > 5
    assert path.stat().st_size > 0

    win.connect_transport(ReplayTransport(path))
    col = Collector(win.bus)
    try:
        wait_until(lambda: win.link.frames_received > 0, what="replayed frames")
        wait_until(lambda: col.fast, what="replayed TELEM_FAST")
    finally:
        col.close()
        win.disconnect_transport()
        pump(0.05)


# ---------------------------------------------------------------------------
# charts


def test_charts_toggle_and_pause(win) -> None:
    with sim_session(win) as (_transport, _col):
        dock = win.charts._docks["alt"]
        action = dock.toggleViewAction()
        assert dock.isVisible()
        action.trigger()
        pump(0.2)  # redraw ticks must survive a hidden card
        assert not dock.isVisible()
        action.trigger()
        pump(0.1)
        assert dock.isVisible()

        wait_until(lambda: len(win.charts.alt.t) > 0, what="alt samples")
        win.charts.pause_btn.setChecked(True)
        pump(0.1)
        frozen = len(win.charts.alt.t)
        pump(0.5)
        assert len(win.charts.alt.t) == frozen, "pause must stop data intake"
        win.charts.pause_btn.setChecked(False)
        wait_until(lambda: len(win.charts.alt.t) > frozen,
                   what="resume grows series")


# ---------------------------------------------------------------------------
# inspector


def test_inspector_filter_pause_clear(win) -> None:
    with sim_session(win) as (_transport, _col):
        panel = win.inspector_panel
        win.commander.ping()  # guarantees at least one ACK entry
        wait_until(lambda: len(panel._entries) > 0, what="inspector entries")
        wait_until(lambda: panel.table.rowCount() > 0, what="inspector rows")

        # Filter narrows to a single message type.
        idx = panel.filter.findData(int(m.MsgType.ACK))
        assert idx > 0
        panel.filter.setCurrentIndex(idx)
        wait_until(lambda: panel.table.rowCount() > 0, what="filtered rows")
        for r in range(panel.table.rowCount()):
            assert panel.table.item(r, 2).text() == "ACK"
        panel.filter.setCurrentIndex(0)  # back to all

        # Pause freezes intake; clear (while paused) empties and stays empty.
        panel.pause_btn.setChecked(True)
        pump(0.1)
        frozen = len(panel._entries)
        pump(0.4)
        assert len(panel._entries) == frozen
        panel._clear()
        pump(0.3)
        assert len(panel._entries) == 0
        assert panel.table.rowCount() == 0
        panel.pause_btn.setChecked(False)
        wait_until(lambda: len(panel._entries) > 0, what="intake resumes")


# ---------------------------------------------------------------------------
# retry semantics: no duplicate stateful commands under lag


class _FakeLink:
    """Records send_frame calls; never acks."""

    def __init__(self) -> None:
        self.sent: list = []

    def send_frame(self, raw: bytes, msg: object = None) -> None:
        self.sent.append(msg)


def test_commander_does_not_retry_stateful() -> None:
    QApplication.instance() or QApplication([])
    link = _FakeLink()
    cmdr = Commander(link)
    timeouts: list[int] = []
    cmdr.ack_received.connect(lambda *_: None)
    cmdr.command_timeout.connect(timeouts.append)

    cmdr.arm(confirmed=True)
    pump(0.9)  # past ACK_TIMEOUT_S: a retry would have fired by now
    arm_sends = [s for s in link.sent if isinstance(s, m.CmdArm)]
    assert len(arm_sends) == 1, "ARM must never be retransmitted"
    assert int(m.MsgType.CMD_ARM) in timeouts, "timeout must be surfaced"

    # Idempotent commands still retry (initial + MAX_RETRIES).
    cmdr.ping()
    pump(1.8)
    ping_sends = [s for s in link.sent if isinstance(s, m.CmdPing)]
    assert len(ping_sends) == 1 + Commander.MAX_RETRIES
    assert int(m.MsgType.CMD_PING) in timeouts
    cmdr.deleteLater()


def test_delayed_ack_causes_no_duplicate_arm(win) -> None:
    """Ack delayed past the retry timeout (event-loop-stall scenario): the
    ARM must go out exactly once and no WRONG_STATE may surface."""
    transport = DelayedTransport(SimTransport(), delay=0.7)
    win.connect_transport(transport)
    col = Collector(win.bus)
    sent_arms: list = []
    win.link.sent.connect(
        lambda _raw, msg: sent_arms.append(msg) if isinstance(msg, m.CmdArm) else None)
    try:
        wait_until(lambda: col.fast, timeout=5.0, what="delayed telemetry")
        win.commander.arm(confirmed=True)
        wait_until(lambda: col.state() == int(m.FlightState.ARMED),
                   timeout=5.0, what="ARMED via delayed link")
        pump(0.6)  # well past where a retry would have been sent
        assert len(sent_arms) == 1, "duplicate ARM sent under lag"
        arm_acks = [a for a in col.acks if a.cmd == int(m.MsgType.CMD_ARM)]
        assert arm_acks and all(a.status == int(m.AckStatus.OK) for a in arm_acks), \
            f"unexpected ARM acks: {arm_acks}"
        win.commander.disarm()
        wait_until(lambda: col.state() == int(m.FlightState.IDLE),
                   timeout=5.0, what="disarm via delayed link")
    finally:
        col.close()
        win.disconnect_transport()
        pump(0.05)
