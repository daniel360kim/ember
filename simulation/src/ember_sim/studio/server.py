"""Runs the Studio on a port of this computer and shows it in the browser."""

from __future__ import annotations

import errno
import ipaddress
import secrets
import signal
import socket
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .app import create_app

DEFAULT_PORT = 8000

_WARNING = """\
WARNING: listening on {host}, not only on this computer. Whoever has the link below can run
programs and read files as you, and the connection is not encrypted. Do this only on a
network you trust; an SSH tunnel (ssh -L 8000:127.0.0.1:8000 HOST) needs no such care.
"""


def serve(workspace: Path, *, runs: Path | None = None, host: str = "127.0.0.1", port: int | None = None, browser: bool = True, max_jobs: int = 2) -> None:
    """Blocks until Ctrl-C, SIGTERM or the terminal closing; running jobs are then asked to stop."""
    sock = listen(host, port)
    private = is_loopback(host)
    token = None if private else secrets.token_urlsafe(24)
    app = create_app(workspace, runs, token=token, max_jobs=max_jobs)
    address = f"http://{_shown_host(host)}:{sock.getsockname()[1]}/" + (f"?token={token}" if token else "")
    if not private:
        print(_WARNING.format(host=host))
    print(f"Ember Studio   {address}\nWorkspace      {app.state.workspace.root}\nRuns           {app.state.runs.root}")
    print("Ctrl-C stops the server and the jobs it started.", flush=True)

    server = uvicorn.Server(uvicorn.Config(app, lifespan="on", log_level="warning", access_log=False, timeout_graceful_shutdown=3, ws_max_size=2**16))
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # ignored under nohup
        signal.signal(signal.SIGHUP, lambda *_: setattr(server, "should_exit", True))
    if browser and private:  # on the network, the link is meant for another computer
        threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()  # the port already accepts connections
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass  # uvicorn repeats the signal after it has shut down in order


def listen(host: str, port: int | None) -> socket.socket:
    """An open port: the given one, or the first that is free from ``DEFAULT_PORT`` up."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    candidates = range(DEFAULT_PORT, DEFAULT_PORT + 20) if port is None else [port]
    for candidate in candidates:
        try:
            return socket.create_server((host, candidate), family=family)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise OSError(f"cannot listen on {host} port {candidate}: {e.strerror}") from None
    raise OSError(f"port {candidates[0]} is in use; choose another one with --port" if port is not None else
                  f"ports {candidates[0]} to {candidates[-1]} are all in use; choose one with --port")


def is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def _shown_host(host: str) -> str:
    """The name to put into a link."""
    if host == "0.0.0.0":
        # The address of the interface that leads out. Connecting a UDP socket sends nothing.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.connect(("192.0.2.1", 9))
                return s.getsockname()[0]
            except OSError:
                return socket.gethostname()
    if host == "::":
        return socket.gethostname()
    return f"[{host}]" if ":" in host else host
