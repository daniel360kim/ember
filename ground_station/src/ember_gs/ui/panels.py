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

    from .command_panel import CommandPanel
    from .plots_panel import PlotsPanel
    from .state_panel import StatePanel

    left = Qt.DockWidgetArea.LeftDockWidgetArea
    right = Qt.DockWidgetArea.RightDockWidgetArea
    docks: list[QDockWidget] = []
    win._docks = docks

    _add_dock(win, StatePanel(win), "Flight State", left, "state_panel", docks)
    _add_dock(win, CommandPanel(win), "Commands", left, "command_panel", docks)
    _add_dock(win, PlotsPanel(win), "Telemetry Plots", right, "plots_panel", docks)

    from .inspector_panel import InspectorPanel
    from .pid_panel import PidPanel
    from .tools_panel import ToolsPanel

    bottom = Qt.DockWidgetArea.BottomDockWidgetArea
    _add_dock(win, PidPanel(win), "PID Tuning", left, "pid_panel", docks)
    _add_dock(win, ToolsPanel(win), "Ground Tools", left, "tools_panel", docks)
    _add_dock(win, InspectorPanel(win), "Packet Inspector", bottom, "inspector_panel", docks)

    from .logs_panel import LogsPanel
    from .selftest_panel import SelfTestPanel

    _add_dock(win, SelfTestPanel(win), "Self Test", bottom, "selftest_panel", docks)
    _add_dock(win, LogsPanel(win), "SD Logs", bottom, "logs_panel", docks)
