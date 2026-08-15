"""Application entry point.

`ember-gs` launches the GUI; `python -m ember_gs.main --smoke` runs a
headless self-check (connects the simulator, verifies telemetry arrives).
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    from ember_gs.core.dotenv import load_dotenv

    load_dotenv()  # per-developer .env (API keys etc.); real env vars win
    parser = argparse.ArgumentParser(prog="ember-gs", description="Ember ground station")
    parser.add_argument("--smoke", action="store_true",
                        help="headless smoke test: sim transport, ~2 s, exit")
    parser.add_argument("--port", help="serial port to auto-connect on startup")
    parser.add_argument("--baud", type=int, default=115200, help="baud for --port")
    parser.add_argument("--screenshot", metavar="PATH", help=argparse.SUPPRESS)
    parser.add_argument("--screenshot-assistant", metavar="PATH", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])

    from ember_gs.ui import theme

    theme.apply(app)

    from ember_gs.ui.main_window import MainWindow

    if args.screenshot:
        return _screenshot(app, args.screenshot)
    if args.screenshot_assistant:
        return _screenshot(app, args.screenshot_assistant, assistant=True)

    win = MainWindow()

    if args.smoke:
        return _smoke(app, win)

    if args.port:
        from ember_gs.core.transport import SerialTransport

        def factory(port=args.port, baud=args.baud):
            return SerialTransport(port, baud)

        win.connect_transport(factory(), factory=factory)

    win.show()
    return app.exec()


def _smoke(app, win) -> int:
    from PySide6.QtCore import QTimer

    from ember_gs.core.sim_transport import SimTransport

    win.connect_transport(SimTransport())
    QTimer.singleShot(2000, app.quit)
    app.exec()
    frames = win.link.frames_received if win.link else 0
    win.disconnect_transport()
    win.close()
    if frames <= 0:
        print("SMOKE FAIL: no frames received from simulator", file=sys.stderr)
        return 1
    print(f"SMOKE OK: {frames} frames received")
    return 0


def _screenshot(app, path: str, assistant: bool = False) -> int:
    """Hidden dev flag: sim telemetry for ~3 s, grab the window, exit.
    With assistant=True the Assistant tab is raised and populated with a
    canned local conversation (no API calls)."""
    from PySide6.QtCore import QTimer

    import os

    from ember_gs.core.sim_transport import SimTransport
    from ember_gs.ui.main_window import MainWindow

    # Never pull the developer's real conversation into a screenshot.
    os.environ.setdefault("EMBER_GS_ASSISTANT_HISTORY", "/dev/null/none.json")

    win = MainWindow(restore_geometry=False)
    win.resize(1600, 950)
    win.show()
    win.connect_bar.mode.set_current_index(1)  # SIM
    win.connect_bar._mode_changed(1)
    win.connect_transport(SimTransport())
    win.connect_bar._set_connected(True)

    if assistant:
        for dock in win._docks:
            if dock.widget() is win.assistant_panel:
                dock.raise_()
        win.assistant_panel.demo_populate()

    def grab():
        win.resize(1600, 950)
        app.processEvents()
        ok = win.grab().save(path)
        print(f"screenshot {'saved to ' + path if ok else 'FAILED'}")
        win.disconnect_transport()
        win.close()
        app.quit()

    QTimer.singleShot(3000, grab)
    app.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
