"""Small reusable widgets for the mission-control look."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import theme


def section_label(text: str) -> QLabel:
    """11px uppercase letter-spaced section header."""
    lbl = QLabel(text.upper())
    lbl.setFont(theme.section_font())
    lbl.setStyleSheet(f"color: {theme.TEXT_DIM}; background: transparent;")
    return lbl


def hairline(vertical: bool = False) -> QFrame:
    line = QFrame()
    line.setObjectName("vhairline" if vertical else "hairline")
    line.setFrameShape(QFrame.Shape.NoFrame)
    return line


def card(margin: int = 16, spacing: int = 12) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(spacing)
    return frame, layout


def set_variant(btn: QPushButton, variant: str) -> None:
    btn.setProperty("variant", variant)
    btn.style().unpolish(btn)
    btn.style().polish(btn)


class StatTile(QWidget):
    """11px uppercase label over a big mono value (+ small unit suffix)."""

    def __init__(self, label: str, value_px: int = 16, color: str | None = None) -> None:
        super().__init__()
        self._color = color or theme.TEXT
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self._label = section_label(label)
        self._value = QLabel("—")
        self._value.setFont(theme.mono_font(px=value_px, weight=500))
        self._value.setStyleSheet(f"color: {self._color}; background: transparent;")
        layout.addWidget(self._label)
        layout.addWidget(self._value)

    def set_value(self, text: str, color: str | None = None) -> None:
        self._value.setText(text)
        c = color or self._color
        self._value.setStyleSheet(f"color: {c}; background: transparent;")


class SegmentedControl(QWidget):
    """Row of exclusive checkable buttons."""

    changed = Signal(int)  # index

    def __init__(self, items: list[str]) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.buttons: list[QPushButton] = []
        for i, text in enumerate(items):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setProperty("seg", "true")
            if i == 0:
                btn.setProperty("segPos", "first")
            elif i == len(items) - 1:
                btn.setProperty("segPos", "last")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            self._group.addButton(btn, i)
            layout.addWidget(btn)
            self.buttons.append(btn)
        self.buttons[0].setChecked(True)
        self._group.idClicked.connect(self.changed.emit)

    def current_index(self) -> int:
        return self._group.checkedId()

    def set_current_index(self, idx: int) -> None:
        self.buttons[idx].setChecked(True)

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802 (Qt naming)
        for b in self.buttons:
            b.setEnabled(enabled)


class StatusDot(QLabel):
    """Small colored circle used as a status LED."""

    def __init__(self, diameter: int = 10) -> None:
        super().__init__()
        self._d = diameter
        self.setFixedSize(diameter, diameter)
        self.set_color(theme.TEXT_DISABLED)

    def set_color(self, color: str) -> None:
        self._color = color
        self.setStyleSheet(
            f"background: {color}; border-radius: {self._d // 2}px; border: none;")

    def color(self) -> str:
        return self._color


class Chip(QLabel):
    """Small rounded status chip (verdicts, badges, counters)."""

    def __init__(self, text: str = "", fg: str = "", bg: str = "") -> None:
        super().__init__(text)
        self.setFont(theme.mono_font(px=11, weight=500))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_colors(fg or theme.TEXT_DIM, bg or theme.SURFACE)

    def set_colors(self, fg: str, bg: str) -> None:
        self.setStyleSheet(
            f"color: {fg}; background: {bg}; border-radius: 4px; padding: 2px 8px;")
