"""Panel installation: builds the header bar, central plots and docks.

Kept separate so main_window stays thin.

Default layout: Mission + Commands as a ~320 px left column, plots grid
dominant in the center, Inspector as a short bottom strip, and
PID / Tools / Self test / Logs tabbed on the right.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget


def _add_dock(win, panel, name: str, area, attr: str, docks: list) -> QDockWidget:
    from . import theme

    dock = QDockWidget(name.upper(), win)
    dock.setObjectName(f"dock_{attr}")
    # Title font on the dock; reset the panel so it doesn't inherit it.
    dock.setFont(theme.sans_font(px=10, weight=600, spacing_pct=8.0))
    panel.setFont(theme.sans_font(px=13))
    dock.setWidget(panel)
    win.addDockWidget(area, dock)
    setattr(win, attr, panel)
    docks.append(dock)
    return dock


def install(win) -> None:
    """Create every panel and attach it to *win*."""
    win.connection_listeners = []

    from .connect_bar import ConnectBar

    win.connect_bar = ConnectBar(win)
    win.addToolBar(win.connect_bar)

    from .charts import ChartsArea
    from .command_panel import CommandPanel
    from .inspector_panel import InspectorPanel
    from .logs_panel import LogsPanel
    from .pid_panel import PidPanel
    from .selftest_panel import SelfTestPanel
    from .state_panel import StatePanel
    from .tools_panel import ToolsPanel

    left = Qt.DockWidgetArea.LeftDockWidgetArea
    right = Qt.DockWidgetArea.RightDockWidgetArea
    bottom = Qt.DockWidgetArea.BottomDockWidgetArea
    from PySide6.QtWidgets import QTabWidget

    win.setTabPosition(right, QTabWidget.TabPosition.North)
    docks: list[QDockWidget] = []
    win._docks = docks

    # Center: dockable chart cards dominate.
    win.charts = ChartsArea(win)
    win.setCentralWidget(win.charts)

    # Left column: mission + commands.
    mission = _add_dock(win, StatePanel(win), "Mission", left, "state_panel", docks)
    commands = _add_dock(win, CommandPanel(win), "Commands", left, "command_panel", docks)

    # Right column: tabbed utility panels.
    from .assistant_panel import AssistantPanel

    pid = _add_dock(win, PidPanel(win), "PID", right, "pid_panel", docks)
    tools = _add_dock(win, ToolsPanel(win), "Tools", right, "tools_panel", docks)
    selftest = _add_dock(win, SelfTestPanel(win), "Self test", right, "selftest_panel", docks)
    logs = _add_dock(win, LogsPanel(win), "Logs", right, "logs_panel", docks)
    assistant = _add_dock(win, AssistantPanel(win), "Assistant", right, "assistant_panel", docks)
    win.tabifyDockWidget(pid, tools)
    win.tabifyDockWidget(tools, selftest)
    win.tabifyDockWidget(selftest, logs)
    win.tabifyDockWidget(logs, assistant)
    pid.raise_()

    # Bottom strip: packet inspector, kept short by default.
    inspector = _add_dock(win, InspectorPanel(win), "Packet inspector", bottom,
                          "inspector_panel", docks)

    win.resizeDocks([mission, commands], [320, 320], Qt.Orientation.Horizontal)
    win.resizeDocks([mission, commands], [300, 400], Qt.Orientation.Vertical)
    win.resizeDocks([pid], [392], Qt.Orientation.Horizontal)
    win.resizeDocks([inspector], [200], Qt.Orientation.Vertical)
