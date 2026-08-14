"""Self-test panel: list on-board tests, run them, show live verdicts."""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m

VERDICT_STYLE = {
    int(m.TestVerdict.PASS): ("PASS", QColor("#2e7d32")),
    int(m.TestVerdict.FAIL): ("FAIL", QColor("#c62828")),
    int(m.TestVerdict.SKIP): ("SKIP", QColor("#9e9e9e")),
    int(m.TestVerdict.RUNNING): ("RUNNING…", QColor("#1565c0")),
}


class SelfTestPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self._rows: dict[int, int] = {}  # test_id -> row
        self._listing = False

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.list_btn = QPushButton("List Tests")
        self.list_btn.clicked.connect(self._list)
        self.run_all_btn = QPushButton("Run Selected")
        self.run_all_btn.clicked.connect(self._run_selected)
        top.addWidget(self.list_btn)
        top.addWidget(self.run_all_btn)
        top.addStretch(1)
        layout.addLayout(top)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["id", "verdict", "detail", ""])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table)

        win.bus.test_result.connect(self._on_result)
        win.connection_listeners.append(self._wire)
        self._wire()

    def _wire(self) -> None:
        enabled = self._win.commander is not None
        self.list_btn.setEnabled(enabled)
        self.run_all_btn.setEnabled(enabled)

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
            self.table.setItem(row, 0, QTableWidgetItem(str(test_id)))
            btn = QPushButton("Run")
            btn.clicked.connect(lambda _=False, tid=test_id: self._run(tid))
            self.table.setCellWidget(row, 3, btn)
        return row

    def _run(self, test_id: int) -> None:
        cmdr = self._win.commander
        if cmdr is not None:
            self._listing = False
            # Firmware sends exactly one final TEST_RESULT; show a local
            # "running" state until it lands.
            row = self._ensure_row(test_id)
            text, color = VERDICT_STYLE[int(m.TestVerdict.RUNNING)]
            item = QTableWidgetItem(text)
            item.setForeground(color)
            self.table.setItem(row, 1, item)
            cmdr.test_run(test_id)

    def _run_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        for test_id, row in self._rows.items():
            if row in rows:
                self._run(test_id)

    def _on_result(self, r: m.TestResult) -> None:
        row = self._ensure_row(r.test_id)
        if self._listing:
            # CMD_TEST_LIST replies use TestResult rows as the listing:
            # verdict SKIP, detail = test name.
            name_item = QTableWidgetItem("—")
            self.table.setItem(row, 1, name_item)
            self.table.setItem(row, 2, QTableWidgetItem(r.detail))
            return
        text, color = VERDICT_STYLE.get(r.verdict, (str(r.verdict), QColor("black")))
        verdict_item = QTableWidgetItem(text)
        verdict_item.setForeground(color)
        self.table.setItem(row, 1, verdict_item)
        self.table.setItem(row, 2, QTableWidgetItem(r.detail))
