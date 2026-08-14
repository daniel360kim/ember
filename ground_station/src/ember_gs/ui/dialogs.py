"""Safety dialogs: typed confirmation for hazardous commands."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)


class TypedConfirmDialog(QDialog):
    """Modal dialog whose OK button stays disabled until the operator types
    the exact confirmation word."""

    def __init__(self, parent, title: str, explanation: str, word: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self._word = word

        layout = QVBoxLayout(self)
        text = QLabel(explanation)
        text.setWordWrap(True)
        layout.addWidget(text)
        layout.addWidget(QLabel(f'Type "{word}" to confirm:'))

        self.edit = QLineEdit()
        self.edit.textChanged.connect(self._check)
        layout.addWidget(self.edit)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._check("")

    def _check(self, _text: str) -> None:
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(self.edit.text() == self._word)

    @staticmethod
    def confirm(parent, title: str, explanation: str, word: str) -> bool:
        dlg = TypedConfirmDialog(parent, title, explanation, word)
        return dlg.exec() == QDialog.DialogCode.Accepted
