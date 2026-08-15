"""Self-test panel: list on-board tests, run them, show live verdicts.

Rows populate dynamically from CMD_TEST_LIST replies (ids and names come from
the wire — nothing is hardcoded). Phased tests report verdict RUNNING first;
the row shows an amber RUNNING chip with an elapsed timer until the final
verdict lands. Run All executes sequentially and warns once about actuator
tests. The deploy-servo cycle is intentionally NOT a test id — it rides the
CMD_DEPLOY_TEST typed-confirmation flow from its own clearly-separated row.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

from . import theme
from .dialogs import TypedConfirmDialog
from .widgets import hairline, section_label, set_variant

VERDICT_STYLE = {
    int(m.TestVerdict.PASS): ("PASS", theme.OK),
    int(m.TestVerdict.FAIL): ("FAIL", theme.DANGER),
    int(m.TestVerdict.SKIP): ("SKIP", theme.TEXT_DIM),
    int(m.TestVerdict.RUNNING): ("RUNNING…", theme.WARN),
}

# Wire contract (docs/protocol.md): ids 8-10 move hardware and are NACKed
# WRONG_STATE unless the vehicle is IDLE.
ACTUATOR_TEST_IDS = frozenset({8, 9, 10})


class _RunAllDialog(QDialog):
    """One-time prompt before Run All when actuator tests are included."""

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run all tests")
        self.setModal(True)
        self.setMinimumWidth(400)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)
        head = QLabel("RUN ALL TESTS")
        head.setFont(theme.sans_font(px=13, weight=600, spacing_pct=8.0))
        head.setStyleSheet(f"color: {theme.WARN};")
        layout.addWidget(head)
        layout.addWidget(hairline())
        text = QLabel("Includes actuator tests (gimbal sweep, buzzer, LED) — "
                      "the vehicle must be secured before servos move.")
        text.setWordWrap(True)
        layout.addWidget(text)
        self.skip_box = QCheckBox("Skip actuator tests")
        layout.addWidget(self.skip_box)
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        ok = QPushButton("Run All")
        set_variant(ok, "primary")
        ok.clicked.connect(self.accept)
        row.addWidget(ok)
        layout.addLayout(row)


class SelfTestPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._rows: dict[int, int] = {}  # test_id -> row
        self._names: dict[int, str] = {}
        self._listing = False
        self._running: dict[int, float] = {}  # test_id -> start monotonic
        self._queue: list[int] = []  # pending Run All sequence
        self._active: int | None = None  # test id awaiting its final verdict
        # A test is only complete once BOTH its final verdict and its Ack have
        # arrived (instant tests ack after the result; phased tests before).
        # Advancing on the result alone fires the next CMD_TEST_RUN while the
        # firmware is still busy and earns a spurious BUSY NACK.
        self._active_acked = False
        self._active_done = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.list_btn = QPushButton("List Tests")
        self.list_btn.clicked.connect(self._list)
        self.run_all_btn = QPushButton("Run All")
        set_variant(self.run_all_btn, "primary")
        self.run_all_btn.clicked.connect(self._run_all)
        self.run_sel_btn = QPushButton("Run Selected")
        self.run_sel_btn.clicked.connect(self._run_selected)
        top.addWidget(self.list_btn)
        top.addWidget(self.run_sel_btn)
        top.addStretch(1)
        top.addWidget(self.run_all_btn)
        layout.addLayout(top)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["TEST", "VERDICT", "DETAIL", ""])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 96)
        self.table.setColumnWidth(2, 72)  # full detail lives in the tooltip
        self.table.setColumnWidth(3, 36)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        layout.addWidget(self.table)

        # --- deploy servo cycle: not a test id, rides CMD_DEPLOY_TEST -------
        layout.addWidget(hairline())
        layout.addWidget(section_label("Deploy servo cycle · not a test id"))
        dep_row = QHBoxLayout()
        dep_row.setSpacing(8)
        self.deploy_btn = QPushButton("Cycle Deploy Servo…")
        set_variant(self.deploy_btn, "dangerOutline")
        self.deploy_btn.clicked.connect(self._deploy_cycle)
        dep_row.addWidget(self.deploy_btn)
        self.deploy_result = QLabel("")
        self.deploy_result.setFont(theme.mono_font(px=11))
        dep_row.addWidget(self.deploy_result, 1)
        layout.addLayout(dep_row)
        note = QLabel("Actuates the parachute deployment servo via the typed "
                      "DEPLOY confirmation — ground + disarmed only.")
        note.setWordWrap(True)
        note.setFont(theme.sans_font(px=11))
        note.setStyleSheet(f"color: {theme.TEXT_DIM};")
        layout.addWidget(note)

        win.bus.test_result.connect(self._on_result)
        win.connection_listeners.append(self._wire)
        self._wire()

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(200)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)
        self._elapsed_timer.start()

    # ------------------------------------------------------------------

    def _wire(self) -> None:
        cmdr = self._win.commander
        enabled = cmdr is not None
        for b in (self.list_btn, self.run_all_btn, self.run_sel_btn, self.deploy_btn):
            b.setEnabled(enabled)
        if cmdr is not None:
            cmdr.ack_received.connect(self._on_ack)
            cmdr.command_timeout.connect(self._on_timeout)
            self._list()  # auto-populate on connect
        else:
            self._queue.clear()
            self._active = None
            self._running.clear()

    def _list(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        self.table.setRowCount(0)
        self._rows.clear()
        self._names.clear()
        self._running.clear()
        self._listing = True
        cmdr.test_list()

    def _ensure_row(self, test_id: int) -> int:
        row = self._rows.get(test_id)
        if row is None:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self._rows[test_id] = row
            self._set_name(row, test_id)
            btn = QPushButton("▶")
            btn.setFixedSize(28, 24)
            btn.setStyleSheet("padding: 0px;")
            btn.setToolTip("Run this test")
            btn.clicked.connect(lambda _=False, tid=test_id: self._run(tid))
            self.table.setCellWidget(row, 3, btn)
        return row

    def _set_name(self, row: int, test_id: int) -> None:
        name = self._names.get(test_id, "")
        text = f"{test_id:>2} · {name}"
        if test_id in ACTUATOR_TEST_IDS:
            text += "  ⚠"
        item = QTableWidgetItem(text)
        item.setForeground(QColor(theme.TEXT))
        if test_id in ACTUATOR_TEST_IDS:
            item.setToolTip("Actuator test — moves hardware; vehicle must be secured")
        self.table.setItem(row, 0, item)

    def _set_verdict(self, row: int, text: str, color: str) -> None:
        item = QTableWidgetItem(text)
        item.setForeground(QColor(color))
        self.table.setItem(row, 1, item)

    # -- running / elapsed ------------------------------------------------

    def _tick_elapsed(self) -> None:
        for tid, started in self._running.items():
            row = self._rows.get(tid)
            if row is not None:
                self._set_verdict(row, f"RUNNING {time.monotonic() - started:.0f}s",
                                  theme.WARN)

    def _run(self, test_id: int) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        self._listing = False
        self._active = test_id
        self._active_acked = False
        self._active_done = False
        self._running[test_id] = time.monotonic()
        row = self._ensure_row(test_id)
        self._set_verdict(row, "RUNNING 0s", theme.WARN)
        self.table.setItem(row, 2, QTableWidgetItem(""))
        cmdr.test_run(test_id)

    def _run_all(self) -> None:
        ids = sorted(self._rows)
        if not ids:
            return
        skip_actuators = False
        if any(t in ACTUATOR_TEST_IDS for t in ids):
            dlg = _RunAllDialog(self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            skip_actuators = dlg.skip_box.isChecked()
        self._run_ids(ids, skip_actuators)

    def _run_ids(self, ids: list[int], skip_actuators: bool) -> None:
        """Post-confirmation Run All body (dialog-free, testable)."""
        if skip_actuators:
            ids = [t for t in ids if t not in ACTUATOR_TEST_IDS]
            for t in sorted(self._rows):
                if t in ACTUATOR_TEST_IDS:
                    self._set_verdict(self._rows[t], "SKIPPED", theme.TEXT_DIM)
        if not ids:
            return
        # Sequential: run one, wait for its final verdict, then the next.
        self._queue = ids[1:]
        self._run(ids[0])

    def _run_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        ids = sorted(t for t, row in self._rows.items() if row in rows)
        if ids:
            self._queue = ids[1:]
            self._run(ids[0])

    def _advance_queue(self) -> None:
        if self._queue:
            self._run(self._queue.pop(0))
        else:
            self._active = None

    def _maybe_advance(self) -> None:
        if self._active is not None and self._active_acked and self._active_done:
            self._advance_queue()

    # -- results -----------------------------------------------------------

    def _on_result(self, r: m.TestResult) -> None:
        row = self._ensure_row(r.test_id)
        if self._listing:
            # CMD_TEST_LIST replies use TestResult rows as the listing:
            # verdict SKIP, detail = test name.
            self._names[r.test_id] = r.detail
            self._set_name(row, r.test_id)
            self._set_verdict(row, "—", theme.TEXT_DISABLED)
            return
        if r.verdict == int(m.TestVerdict.RUNNING):
            self._running.setdefault(r.test_id, time.monotonic())
            return  # elapsed ticker keeps the chip fresh
        # Final verdict.
        self._running.pop(r.test_id, None)
        text, color = VERDICT_STYLE.get(r.verdict, (str(r.verdict), theme.TEXT))
        self._set_verdict(row, text, color)
        detail_item = QTableWidgetItem(r.detail)
        detail_item.setForeground(QColor(theme.TEXT_DIM))
        detail_item.setToolTip(r.detail)
        self.table.setItem(row, 2, detail_item)
        if r.test_id == self._active:
            self._active_done = True
            self._maybe_advance()

    def _on_ack(self, cmd: int, status: int) -> None:
        if cmd == int(m.MsgType.CMD_DEPLOY_TEST):
            try:
                name = m.AckStatus(status).name
            except ValueError:
                name = str(status)
            ok = status == int(m.AckStatus.OK)
            self.deploy_result.setText(name if ok else f"REFUSED · {name}")
            self.deploy_result.setStyleSheet(
                f"color: {theme.OK if ok else theme.DANGER};")
            return
        if cmd != int(m.MsgType.CMD_TEST_RUN):
            return
        if status == int(m.AckStatus.OK):
            self._active_acked = True
            self._maybe_advance()
            return
        # NACK (BUSY / WRONG_STATE / …): no TEST_RESULT will follow.
        if self._active is not None:
            row = self._rows.get(self._active)
            self._running.pop(self._active, None)
            if row is not None:
                try:
                    name = m.AckStatus(status).name
                except ValueError:
                    name = str(status)
                self._set_verdict(row, f"NACK · {name}", theme.DANGER)
            self._advance_queue()

    def _on_timeout(self, cmd: int) -> None:
        """No ack ever arrived for CMD_TEST_RUN — don't stall the queue."""
        if cmd != int(m.MsgType.CMD_TEST_RUN) or self._active is None:
            return
        row = self._rows.get(self._active)
        self._running.pop(self._active, None)
        if row is not None:
            self._set_verdict(row, "TIMEOUT", theme.DANGER)
        self._advance_queue()

    # -- deploy servo cycle ---------------------------------------------------

    def _deploy_cycle(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        ok = TypedConfirmDialog.confirm(
            self, "Deploy test",
            "This actuates the parachute deployment servo NOW. Keep hands and "
            "the recovery bay clear. Only allowed on the ground while disarmed.",
            "DEPLOY")
        if ok:
            self.deploy_result.setText("sent…")
            self.deploy_result.setStyleSheet(f"color: {theme.TEXT_DIM};")
            cmdr.deploy_test(confirmed=True)
