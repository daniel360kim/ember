"""Panel installation: builds all docks onto the MainWindow.

Kept separate so main_window stays thin.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget


def _add_dock(win, panel, name: str, area, attr: str, docks: list) -> QDockWidget:
    dock = QDockWidget(name, win)
    dock.setObjectName(f"dock_{attr}")
    dock.setWidget(panel)
    win.addDockWidget(area, dock)
    setattr(win, attr, panel)
    docks.append(dock)
    return dock


def install(win) -> None:
    """Create every panel dock and attach it to *win*."""
    win.connection_listeners = []

    from .connect_bar import ConnectBar

    win.connect_bar = ConnectBar(win)
    win.addToolBar(win.connect_bar)
