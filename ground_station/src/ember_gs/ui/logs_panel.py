"""SD log panel: list logs, download with progress + CRC verify, save."""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ember_proto import messages as m
from ember_gs.core.log_store import LogStore

from . import theme
from .widgets import set_variant


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n} B"


class LogsPanel(QWidget):
    def __init__(self, win) -> None:
        super().__init__()
        self._win = win
        self.store = LogStore()
        self._active_index: int | None = None
        self._last_data: bytes | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.list_btn = QPushButton("List Logs")
        self.list_btn.clicked.connect(self._list)
        self.download_btn = QPushButton("Download")
        set_variant(self.download_btn, "primary")
        self.download_btn.clicked.connect(self._download)
        self.save_btn = QPushButton("Save…")
        self.save_btn.clicked.connect(self._save)
        self.save_btn.setEnabled(False)
        top.addWidget(self.list_btn)
        top.addWidget(self.download_btn)
        top.addWidget(self.save_btn)
        top.addStretch(1)
        layout.addLayout(top)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["#", "NAME", "SIZE"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 44)
        self.table.setColumnWidth(2, 90)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        layout.addWidget(self.table)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setFont(theme.mono_font(px=11))
        self.status.setStyleSheet(f"color: {theme.TEXT_DIM};")
        layout.addWidget(self.status)

        win.bus.log_info.connect(self._on_info)
        win.bus.log_chunk.connect(self._on_chunk)
        win.bus.log_end.connect(self._on_end)
        win.connection_listeners.append(self._wire)
        self._wire()

    def _wire(self) -> None:
        enabled = self._win.commander is not None
        self.list_btn.setEnabled(enabled)
        self.download_btn.setEnabled(enabled)

    def _list(self) -> None:
        cmdr = self._win.commander
        if cmdr is None:
            return
        self.table.setRowCount(0)
        self.store.infos.clear()
        cmdr.log_list()

    def _on_info(self, info: m.LogInfo) -> None:
        self.store.on_log_info(info)
        row = self.table.rowCount()
        self.table.insertRow(row)
        idx_item = QTableWidgetItem(str(info.index))
        idx_item.setForeground(QColor(theme.TEXT_DIM))
        size_item = QTableWidgetItem(_human_size(info.size_bytes))
        size_item.setForeground(QColor(theme.TEXT_DIM))
        self.table.setItem(row, 0, idx_item)
        self.table.setItem(row, 1, QTableWidgetItem(info.name))
        self.table.setItem(row, 2, size_item)

    def _selected_index(self) -> int | None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not rows:
            return None
        item = self.table.item(min(rows), 0)
        return int(item.text()) if item else None

    def _download(self) -> None:
        cmdr = self._win.commander
        index = self._selected_index()
        if cmdr is None or index is None:
            self.status.setText("Select a log row first.")
            return
        self._active_index = index
        self._last_data = None
        self.save_btn.setEnabled(False)
        self.store.start_download(index)
        self.progress.setValue(0)
        self.status.setText(f"downloading log {index}…")
        self.status.setStyleSheet(f"color: {theme.TEXT_DIM};")
        cmdr.log_read(index)

    def _on_chunk(self, chunk: m.LogChunk) -> None:
        dl = self.store.on_log_chunk(chunk)
        if dl is None or chunk.index != self._active_index:
            return
        if dl.expected_size:
            self.progress.setValue(min(100, int(100 * dl.bytes_received / dl.expected_size)))

    def _on_end(self, end: m.LogEnd) -> None:
        dl = self.store.on_log_end(end)
        if dl is None or end.index != self._active_index:
            return
        if dl.gaps:
            self.status.setText(f"download FAILED · missing chunks {dl.gaps[:10]}")
            self.status.setStyleSheet(f"color: {theme.DANGER};")
            return
        data = dl.assemble()
        if dl.crc_ok:
            self.progress.setValue(100)
            self._last_data = data
            self.save_btn.setEnabled(True)
            records = dl.decode()
            self.status.setText(
                f"log {end.index} · {_human_size(len(data))} · CRC OK · "
                f"{len(records)} records decoded")
            self.status.setStyleSheet(f"color: {theme.OK};")
        else:
            self.status.setText(f"download FAILED · CRC mismatch on log {end.index}")
            self.status.setStyleSheet(f"color: {theme.DANGER};")

    def _save(self) -> None:
        if self._last_data is None:
            return
        info = self.store.infos.get(self._active_index or -1)
        suggested = info.name if info else f"log_{self._active_index}.bin"
        path, _ = QFileDialog.getSaveFileName(self, "Save log", suggested)
        if path:
            with open(path, "wb") as f:
                f.write(self._last_data)
            self.status.setText(f"saved to {path}")
            self.status.setStyleSheet(f"color: {theme.TEXT_DIM};")
