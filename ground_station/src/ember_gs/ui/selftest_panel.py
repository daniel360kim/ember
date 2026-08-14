"""Self-test panel: list on-board tests, run them, show live verdicts."""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

from . import theme
from .widgets import set_variant

VERDICT_STYLE = {
    int(m.TestVerdict.PASS): ("PASS", theme.OK),
    int(m.TestVerdict.FAIL): ("FAIL", theme.DANGER),
    int(m.TestVerdict.SKIP): ("SKIP", theme.TEXT_DIM),
    int(m.TestVerdict.RUNNING): ("RUNNING…", theme.WARN),
}


class SelfTestPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._rows: dict[int, int] = {}  # test_id -> row
        self._listing = False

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
        self.table.setHorizontalHeaderLabels(["ID", "VERDICT", "DETAIL", ""])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 44)
        self.table.setColumnWidth(1, 100)
        self.table.setColumnWidth(3, 72)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        layout.addWidget(self.table)

        win.bus.test_result.connect(self._on_result)
        win.connection_listeners.append(self._wire)
        self._wire()

    def _wire(self) -> None:
        enabled = self._win.commander is not None
        self.list_btn.setEnabled(enabled)
        self.run_all_btn.setEnabled(enabled)
        self.run_sel_btn.setEnabled(enabled)

    def _list(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        self.table.setRowCount(0)
        self._rows.clear()
        self._listing = True
        cmdr.test_list()

    def _ensure_row(self, test_id: int) -> int:
        row = self._rows.get(test_id)
        if row is None:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self._rows[test_id] = row
            id_item = QTableWidgetItem(str(test_id))
            id_item.setForeground(QColor(theme.TEXT_DIM))
            self.table.setItem(row, 0, id_item)
            btn = QPushButton("Run")
            btn.setFixedHeight(24)
            btn.clicked.connect(lambda _=False, tid=test_id: self._run(tid))
            self.table.setCellWidget(row, 3, btn)
        return row

    def _set_verdict(self, row: int, text: str, color: str) -> None:
        item = QTableWidgetItem(text)
        item.setForeground(QColor(color))
        self.table.setItem(row, 1, item)

    def _run(self, test_id: int) -> None:
        cmdr = self._win.commander
        if cmdr is not None:
            self._listing = False
            # Firmware sends exactly one final TEST_RESULT; show a local
            # "running" state until it lands.
            row = self._ensure_row(test_id)
            self._set_verdict(row, *VERDICT_STYLE[int(m.TestVerdict.RUNNING)])
            cmdr.test_run(test_id)

    def _run_all(self) -> None:
        for test_id in list(self._rows):
            self._run(test_id)

    def _run_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        for test_id, row in self._rows.items():
            if row in rows:
                self._run(test_id)

    def _on_result(self, r: m.TestResult) -> None:
        row = self._ensure_row(r.test_id)
        detail_item = QTableWidgetItem(r.detail)
        detail_item.setForeground(QColor(theme.TEXT_DIM))
        if self._listing:
            # CMD_TEST_LIST replies use TestResult rows as the listing:
            # verdict SKIP, detail = test name.
            self._set_verdict(row, "—", theme.TEXT_DISABLED)
            self.table.setItem(row, 2, detail_item)
            return
        text, color = VERDICT_STYLE.get(r.verdict, (str(r.verdict), theme.TEXT))
        self._set_verdict(row, text, color)
        self.table.setItem(row, 2, detail_item)
