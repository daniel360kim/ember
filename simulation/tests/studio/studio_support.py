"""What the server tests share."""

import contextlib
import os
import socket
import threading
import time

import uvicorn

ADDRESS = "http://127.0.0.1:8000"

VEHICLE = {
    "name": "Test Rocket",
    "stages": [{
        "body": [
            {"type": "nose_cone", "length": 0.2, "diameter": 0.05},
            {"type": "body_tube", "length": 0.6, "diameter": 0.05},
        ],
        "parts": [{"type": "fin_set", "count": 4}],
        "motors": [{"motor": "Estes F15"}],
    }],
}

#: Names that must never become a path.
HOSTILE = ["", ".", "..", "../secrets", "..\\secrets", "/etc/passwd", "a/b", "a\\b", ".hidden", "a\0b", "a\nb", "C:evil", "a.", "a ", "x" * 200, "nul"]


def until(condition, timeout=20.0):
    """Wait for a condition set by another process and return its value."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if value := condition():
            return value
        time.sleep(0.02)
    raise AssertionError("timed out")


def alive(pid):
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        return False


@contextlib.contextmanager
def serving(app, **options):
    """The app behind a real server on a free port; yields its port."""
    sock = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", **options))
    thread = threading.Thread(target=server.run, args=([sock],))
    thread.start()
    try:
        until(lambda: server.started)
        yield sock.getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(30)
