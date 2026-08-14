"""Application entry point.

`ember-gs` launches the GUI; `python -m ember_gs.main --smoke` runs a
headless self-check (connects the simulator, verifies telemetry arrives).
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ember-gs", description="Ember ground station")
    parser.add_argument("--smoke", action="store_true",
                        help="headless smoke test: sim transport, ~2 s, exit")
    parser.add_argument("--port", help="serial port to auto-connect on startup")
    parser.add_argument("--baud", type=int, default=115200, help="baud for --port")
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])

    from ember_gs.ui.main_window import MainWindow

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


if __name__ == "__main__":
    raise SystemExit(main())
