"""``ember-gs``: starts the ground station and shows it in the browser."""

from __future__ import annotations

import argparse
import errno
import signal
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from .core.dotenv import load_dotenv
from .core.files import data_folder
from .core.station import Station
from .core.transport import TransportError
from .server.app import create_app

DEFAULT_PORT = 8100


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ember-gs", description="Ember ground station. Connects by itself when exactly one flight computer is plugged in.")
    parser.add_argument("--port", metavar="NAME", help="connect to this serial port, for example COM5 or /dev/cu.usbmodem1101")
    parser.add_argument("--sim", action="store_true", help="connect to the simulated board")
    parser.add_argument("--data", type=Path, metavar="FOLDER", help="where flights and settings are kept (default: ~/Ember/Ground Station)")
    parser.add_argument("--http-port", type=int, metavar="N", help=f"port of the page (default: the first free one from {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--smoke", action="store_true", help="only check that the program runs: listen to the simulated board for two seconds")
    args = parser.parse_args(argv)
    if args.smoke:
        return _smoke()
    load_dotenv()

    try:
        sock = listen(args.http_port)
    except OSError as e:
        print(f"The ground station cannot start: {e}", file=sys.stderr)
        return 1
    station = Station(args.data or data_folder())
    try:
        if args.sim:
            station.connect_sim()
        elif args.port:
            station.connect_serial(args.port)
        else:
            station.connect_by_itself = True
    except TransportError as e:
        print(e, file=sys.stderr)       # the page has the list of ports
    address = f"http://127.0.0.1:{sock.getsockname()[1]}/"
    print(f"Ember ground station   {address}\nFlights and settings   {station.folder}\nCtrl-C stops it.", flush=True)

    server = uvicorn.Server(uvicorn.Config(create_app(station), lifespan="on", log_level="warning", access_log=False, timeout_graceful_shutdown=2, ws_max_size=2**16))
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:    # the terminal was closed
        signal.signal(signal.SIGHUP, lambda *_: setattr(server, "should_exit", True))
    if not args.no_browser:
        threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass    # uvicorn repeats the signal after it has shut down in order
    finally:
        station.close()     # keeps the recording, also when the server did not get to it
    return 0


def listen(port: int | None) -> socket.socket:
    """An open port on this computer only."""
    candidates = range(DEFAULT_PORT, DEFAULT_PORT + 20) if port is None else [port]
    for candidate in candidates:
        try:
            return socket.create_server(("127.0.0.1", candidate))
        except OSError as e:
            if e.errno not in (errno.EADDRINUSE, errno.EACCES):      # Windows says EACCES for ports that others have reserved
                raise
    raise OSError(f"port {port} is in use; choose another one with --http-port" if port is not None else
                  f"ports {candidates[0]} to {candidates[-1]} are all in use; choose one with --http-port")


def _smoke() -> int:
    with tempfile.TemporaryDirectory() as folder:
        station = Station(Path(folder))
        station.connect_sim()
        time.sleep(2.0)
        view = station.view()
        station.close()
    rows, checks = view["link"]["rate"], len(view["checks"]["auto"])
    if view["link"]["status"] != "live" or view["servos"]["known"] != "board":
        print(f"The simulated board does not answer: {view['link']}", file=sys.stderr)
        return 1
    print(f"In order: {rows} messages a second, {checks} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
