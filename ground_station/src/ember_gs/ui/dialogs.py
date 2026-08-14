"""Safety dialogs: typed confirmation for hazardous commands."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from . import theme
from .widgets import hairline, set_variant


class TypedConfirmDialog(QDialog):
    """Modal dialog whose confirm button stays disabled until the operator
    types the exact confirmation word."""

    def __init__(self, parent, title: str, explanation: str, word: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(420)
        self._word = word

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        heading = QLabel(title.upper())
        heading.setFont(theme.sans_font(px=13, weight=600, spacing_pct=8.0))
        heading.setStyleSheet(f"color: {theme.DANGER};")
        layout.addWidget(heading)
        layout.addWidget(hairline())

        text = QLabel(explanation)
        text.setWordWrap(True)
        text.setStyleSheet(f"color: {theme.TEXT};")
        layout.addWidget(text)

        prompt = QLabel(f'Type "{word}" to confirm')
        prompt.setFont(theme.sans_font(px=11, weight=600, spacing_pct=6.0))
        prompt.setStyleSheet(f"color: {theme.TEXT_DIM};")
        layout.addWidget(prompt)

        self.edit = QLineEdit()
        self.edit.setFont(theme.mono_font(px=14, weight=500))
        self.edit.setPlaceholderText(word)
        self.edit.textChanged.connect(self._check)
        layout.addWidget(self.edit)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)
        self.ok_btn = QPushButton(word)
        set_variant(self.ok_btn, "danger")
        self.ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.ok_btn)
        layout.addLayout(btn_row)
        self._check("")

    def _check(self, _text: str) -> None:
        self.ok_btn.setEnabled(self.edit.text() == self._word)

    @staticmethod
    def confirm(parent, title: str, explanation: str, word: str) -> bool:
        dlg = TypedConfirmDialog(parent, title, explanation, word)
        return dlg.exec() == QDialog.DialogCode.Accepted
