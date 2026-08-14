"""Main window: assembles the dock panels around the core link objects."""

from __future__ import annotations

import gc
from typing import Callable, Optional

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QLabel, QMainWindow, QStatusBar

from ember_proto.messages import PROTOCOL_VERSION
from ember_gs.core.bus import MessageBus
from ember_gs.core.commander import Commander
from ember_gs.core.link import LinkWorker
from ember_gs.core.transport import Transport

from . import theme

# Bumped whenever the default dock layout changes, so stale saved states
# from older layouts are discarded instead of scrambling the new design.
# (The chart docks inside the central area version separately:
# charts.CHARTS_STATE_VERSION.)
_STATE_VERSION = 3


class MainWindow(QMainWindow):
    def __init__(self, restore_geometry: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("Ember Ground Station")
        self.setMinimumSize(1280, 800)
        self.resize(1440, 900)

        self.bus = MessageBus(parent=self)
        self.link: Optional[LinkWorker] = None
        self.commander: Optional[Commander] = None

        self._status_conn = QLabel("disconnected")
        self._status_conn.setFont(theme.mono_font(px=11))
        self._status_proto = QLabel("")
        self._status_proto.setFont(theme.mono_font(px=11))
        self._status_version = QLabel(f"PROTO v{PROTOCOL_VERSION}")
        self._status_version.setFont(theme.mono_font(px=11))
        bar = QStatusBar()
        bar.setSizeGripEnabled(False)
        bar.addWidget(self._status_conn)
        bar.addPermanentWidget(self._status_proto)
        bar.addPermanentWidget(self._status_version)
        self.setStatusBar(bar)

        # Version-error banner: polled at 1 Hz (checking on every message —
        # ~100/s — wasted main-thread time for a counter that rarely changes).
        self._version_timer = QTimer(self)
        self._version_timer.setInterval(1000)
        self._version_timer.timeout.connect(self._check_version_errors)
        self._version_timer.start()

        self._build_panels()
        if restore_geometry:
            self._restore_geometry()
            self.charts.restore_layout()

        # The full widget tree (thousands of Qt/pyqtgraph wrappers) exists for
        # the life of the window; without this, every gen-2 GC re-scans it and
        # stalls the event loop for tens of milliseconds every few seconds.
        gc.collect()
        gc.freeze()

    # -- panels (filled in by ui modules) ------------------------------------

    def _build_panels(self) -> None:
        from . import panels

        panels.install(self)

    # -- connection management -----------------------------------------------

    def connect_transport(self, transport: Transport,
                          factory: Optional[Callable[[], Transport]] = None) -> None:
        """Attach a transport: start the link thread, wire bus + commander."""
        self.disconnect_transport()
        self.link = LinkWorker(transport, transport_factory=factory)
        self.link.message_received.connect(self.bus.dispatch)
        self.link.link_up.connect(lambda d: self._status_conn.setText(d))
        self.link.link_down.connect(lambda: self._status_conn.setText("disconnected"))
        self.link.link_error.connect(lambda e: self._status_conn.setText(f"link error: {e}"))
        self.commander = Commander(self.link)
        self.commander.setParent(self)
        self.bus.ack.connect(self.commander.on_ack)
        self.link.start()
        self.connection_changed()

    def disconnect_transport(self) -> None:
        if self.commander is not None:
            self.bus.ack.disconnect(self.commander.on_ack)
            self.commander.deleteLater()
            self.commander = None
        if self.link is not None:
            self.link.stop()
            self.link.deleteLater()
            self.link = None
        self._status_conn.setText("disconnected")
        self.connection_changed()

    def connection_changed(self) -> None:
        """Notify panels that link/commander were replaced. Overridden hook —
        panels connect to this via the `connection_listeners` list."""
        for cb in getattr(self, "connection_listeners", []):
            cb()

    # -- operator-gated actions (used by CommandPanel and the assistant) --------

    def confirm_and_arm(self) -> bool:
        """Typed ARM confirmation, then arm. Returns whether the operator
        confirmed. Every arm request — human or assistant — goes through here."""
        from .dialogs import TypedConfirmDialog

        if self.commander is None:
            return False
        ok = TypedConfirmDialog.confirm(
            self, "Arm vehicle",
            "Arming makes the vehicle LIVE: the deployment servo will actuate on "
            "flight events and the flight state machine can enter BOOST. "
            "Ensure the pad area is clear before arming.",
            "ARM")
        if ok:
            self.commander.arm(confirmed=True)
        return ok

    def confirm_and_deploy_test(self) -> bool:
        from .dialogs import TypedConfirmDialog

        if self.commander is None:
            return False
        ok = TypedConfirmDialog.confirm(
            self, "Deploy test",
            "This actuates the parachute deployment servo NOW. Keep hands and "
            "the recovery bay clear. Only allowed on the ground while disarmed.",
            "DEPLOY")
        if ok:
            self.commander.deploy_test(confirmed=True)
        return ok

    def _check_version_errors(self) -> None:
        if self.link is not None and self.link.parser.version_errors > 0:
            self._status_proto.setText(
                f"VERSION MISMATCH · {self.link.parser.version_errors} frames dropped")
            self._status_proto.setStyleSheet(f"color: {theme.WARN}; font-weight: bold;")

    # -- geometry ------------------------------------------------------------

    def _restore_geometry(self) -> None:
        settings = QSettings("ember", "ground_station")
        geo = settings.value("geometry")
        state = settings.value("windowState")
        if geo is not None:
            self.restoreGeometry(geo)
        if state is not None:
            self.restoreState(state, _STATE_VERSION)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        settings = QSettings("ember", "ground_station")
        settings.setValue("geometry", self.saveGeometry())
        settings.setValue("windowState", self.saveState(_STATE_VERSION))
        self.charts.save_layout()
        self.disconnect_transport()
        super().closeEvent(event)
