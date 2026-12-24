"""``ember studio`` as a person starts it: a process of its own, ended by a signal."""

import os
import re
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from studio_support import until

from ember_sim.runs import RunStore
from ember_sim.studio import server

HERE = Path(__file__).parent
PROGRAM = """
import sys
from ember_sim.studio import processes
processes.JOB_COMMAND = (sys.executable, {toy!r})
from ember_sim.cli import main
sys.exit(main())
""".format(toy=str(HERE / "toy_jobs.py"))


@pytest.fixture
def studio(tmp_path):
    """Starts the program and returns it with the text it printed."""
    started = []

    def start(*args):
        env = {**os.environ, "PYTHONPATH": str(HERE.parents[1] / "src"), "XDG_CACHE_HOME": str(tmp_path / "cache")}
        env.pop("EMBER_RUNS", None)
        process = subprocess.Popen(
            [sys.executable, "-c", PROGRAM, "studio", "--workspace", str(tmp_path), "--port", "0", "--no-browser", *args],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        started.append(process)
        text = ""
        while "Ctrl-C" not in text:
            line = process.stdout.readline()
            assert line, process.stderr.read()
            text += line
        return process, text

    yield start
    for process in started:
        if process.poll() is None:
            process.kill()
        process.communicate()


def test_the_first_requests_may_come_all_at_once(studio, vehicle):
    """They come in many threads while another one loads the physics, and Python gives up threads that wait for each other's modules."""
    process, text = studio()
    address = re.search(r"http://127\.0\.0\.1:\d+/", text)[0] + "api/"
    asked = [("GET", path, None) for path in ("meta", "vehicles", "motors", "schemas", "runs", "deploy/firmware", "logs", "algorithms")]
    asked += [("POST", "vehicles/analyze", {"spec": vehicle}), ("POST", "motors/resolve", {"motor": "Estes F15"})]
    with ThreadPoolExecutor(len(asked)) as threads:
        answers = list(threads.map(lambda what: httpx.request(what[0], address + what[1], json=what[2], timeout=60), asked))
    assert [r.status_code < 500 or r.status_code == 501 for r in answers] == [True] * len(asked), [r.text[:200] for r in answers]


@pytest.mark.skipif(os.name == "nt", reason="signals")
@pytest.mark.parametrize("how, code", [("SIGINT", 0), ("SIGTERM", -signal.SIGTERM), ("SIGHUP", 0)])
def test_ending_the_server_ends_its_jobs(studio, tmp_path, vehicle, how, code):
    process, text = studio()
    address = re.search(r"http://127\.0\.0\.1:\d+/", text)[0]
    assert str(tmp_path) in text and "WARNING" not in text
    assert httpx.get(address + "api/runs", timeout=30).json() == []  # answers as soon as the address is printed
    r = httpx.post(address + "api/runs", json={"kind": "train", "config": {"name": "wait", "vehicle": vehicle}}, timeout=30)
    run = RunStore(tmp_path / "runs").get(r.json()["id"])
    until(lambda: run.info["status"] == "running")
    process.send_signal(getattr(signal, how))
    _, err = process.communicate(timeout=30)
    assert process.returncode == code and "1 running job" in err and "Traceback" not in err
    assert run.info["status"] == "stopped" and run.info["summary"] == {"finished": "cleanly"}


def test_listening_on_the_network_needs_the_printed_link(studio):
    _, text = studio("--host", "0.0.0.0")
    assert "WARNING" in text
    port, token = re.search(r"http://[^/]+:(\d+)/\?token=(\S+)", text).groups()
    assert len(token) >= 32
    address = f"http://127.0.0.1:{port}"
    assert httpx.get(address + f"/api/runs?token={token}", timeout=30).json() == []
    assert httpx.get(address + "/api/runs").status_code == 401
    assert httpx.get(address + f"/?token={token}").status_code == 303


def test_ports(monkeypatch):
    with server.listen("127.0.0.1", 0) as busy:
        port = busy.getsockname()[1]
        with pytest.raises(OSError, match=f"port {port} is in use; choose another"):
            server.listen("127.0.0.1", port)
        monkeypatch.setattr(server, "DEFAULT_PORT", port)
        with server.listen("127.0.0.1", None) as other:
            assert port < other.getsockname()[1] < port + 20
    with pytest.raises(OSError, match="cannot listen on 203.0.113.1"):  # not an address of this computer
        server.listen("203.0.113.1", 0)


@pytest.mark.parametrize("host, loopback", [("127.0.0.1", True), ("localhost", True), ("::1", True), ("0.0.0.0", False), ("192.168.1.2", False), ("mybox", False)])
def test_loopback(host, loopback):
    assert server.is_loopback(host) is loopback


def test_the_browser_is_opened_only_for_a_private_server(monkeypatch, workspace, capsys):
    opened = []

    class Thread:
        def __init__(self, target, args, daemon):
            self.start = lambda: opened.append(args[0])

    monkeypatch.setattr(server.threading, "Thread", Thread)
    monkeypatch.setattr(server.uvicorn.Server, "run", lambda self, sockets: sockets[0].close())
    monkeypatch.setattr(server.signal, "signal", lambda *a: None)
    server.serve(workspace.root, port=0)
    server.serve(workspace.root, port=0, host="0.0.0.0")
    server.serve(workspace.root, port=0, browser=False)
    assert len(opened) == 1 and opened[0].startswith("http://127.0.0.1:")
