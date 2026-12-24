"""What the server tests share."""

import contextlib
import socket
import threading
import time

import uvicorn

from ember_sim.core import memory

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
    """A process that has ended takes no memory, whether or not somebody has taken notice."""
    return memory.taken_by(pid) > 0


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
