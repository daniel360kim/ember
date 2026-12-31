"""Requests, the live feed, and who may talk to the server."""

from __future__ import annotations

import json
import struct
import time

import numpy as np
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ember_gs.core import station as station_module
from ember_gs.core.transport import TransportError
from ember_gs.server.app import create_app
from ember_gs.server.security import BodyLimit
from ember_gs_sim.board import _earlier_flight

from .conftest import connect, wait

HOST = "http://127.0.0.1:8100"


@pytest.fixture
def client(station, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<title>Ember</title>")
    (static / "assets" / "main-abc.js").write_text("1")
    with TestClient(create_app(station, static), base_url=HOST) as client:
        yield client


def decode(data: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """As the browser does it."""
    assert data[:4] == b"EMB1"
    size, = struct.unpack_from("<I", data, 4)
    header = json.loads(data[8:8 + size])
    assert (8 + size) % 8 == 0
    return header, {name: np.frombuffer(data, "<" + a["dtype"], a["shape"][0], 8 + size + a["offset"]) for name, a in header["arrays"].items()}


# --- who may ask ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("headers", [
    {"origin": "https://example.com"}, {"origin": "http://127.0.0.1:9999"}, {"host": "evil.example:8100"}, {"sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors"},
])
def test_other_pages_are_turned_away(client, station, headers):
    connect(station)
    assert client.post("/api/command", json={"name": "arm", "args": {"confirm": "ARM"}}, headers=headers).status_code == 403
    assert station.board.phase == "IDLE"
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/live", headers={"host": "127.0.0.1:8100"} | headers):
            pass


def test_own_page_is_served(client):
    page = client.get("/", headers={"origin": HOST})
    assert page.status_code == 200 and "Ember" in page.text and page.headers["cache-control"] == "no-cache"
    assert page.headers["content-security-policy"] == "frame-ancestors 'none'"
    assert "immutable" in client.get("/assets/main-abc.js").headers["cache-control"]
    assert client.get("/api/nothing").status_code == 404
    assert client.get("/../../etc/passwd").status_code == 404


def test_body_limit():
    async def take(request: Request) -> JSONResponse:
        return JSONResponse(len(await request.body()))

    client = TestClient(BodyLimit(Starlette(routes=[Route("/", take, methods=["POST"])]), limit=1000))
    assert client.post("/", content=b"x" * 1000).json() == 1000
    assert client.post("/", content=b"x" * 1001).status_code == 413
    assert client.post("/", content=iter([b"x" * 600, b"x" * 600])).status_code == 413


def test_without_pages_it_says_how_to_build_them(station, tmp_path):
    with TestClient(create_app(station, tmp_path / "none"), base_url=HOST) as client:
        answer = client.get("/")
        assert answer.status_code == 503 and "npm run build" in answer.text


# --- requests ---------------------------------------------------------------------------------------------------------------


def test_connect_command_disconnect(client, station):
    assert client.get("/api/meta").json()["protocols"] == [1, 2]
    assert client.post("/api/connect", json={"source": "sim"}).status_code == 204
    wait(station, lambda: station.board.phase == "IDLE" and station.gains.board["y"])
    assert client.post("/api/command", json={"name": "center"}).json() == {"ok": True, "message": "Nozzle centered"}
    assert client.post("/api/command", json={"name": "jog", "args": {"x": 99, "y": 0}}).json() == {"ok": False, "message": "X has to be between -5 and 5."}
    assert client.post("/api/command", json={"name": "jog", "args": {"x": "1; drop", "y": 0}}).json()["message"] == "X has to be a number."
    assert not client.post("/api/command", json={"name": "jog", "args": {"z": 1}}).json()["ok"]
    assert client.post("/api/sim", json={"lean": [5, 0]}).status_code == 204
    assert client.post("/api/sim", json={"lean": [500, 0]}).status_code == 409
    assert client.post("/api/disconnect").status_code == 204 and station.source is None


def test_why_a_port_cannot_be_opened(client, station, monkeypatch):
    def busy(port, baud=115200):
        raise TransportError(f"{port} is in use by another program")

    monkeypatch.setattr(station_module, "SerialTransport", busy)
    station.connect_by_itself = True
    answer = client.post("/api/connect", json={"source": "serial", "port": "COM5"})
    assert (answer.status_code, answer.json()["detail"]) == (409, "COM5 is in use by another program")
    assert station.connect_by_itself        # it goes on trying
    client.post("/api/disconnect")
    assert not station.connect_by_itself    # the port may be wanted for flashing


def test_flights(client):
    log = _earlier_flight()
    info = client.post("/api/flights", files={"file": ("Best flight.bin", log)}).json()
    assert info["name"] == "Best_flight" and info["flew"] and info["id"] == client.get("/api/flights").json()[0]["id"]
    header, columns = decode(client.get(f"/api/flights/{info['id']}/data?n=1000").content)
    assert header["info"]["id"] == info["id"] and 500 < len(columns["t"]) <= 1100 and columns["t"].dtype == np.float64
    assert client.get(f"/api/flights/{info['id']}/file").content == log
    csv = client.get(f"/api/flights/{info['id']}/csv")
    assert csv.text.startswith("t (s),") and "attachment" in csv.headers["content-disposition"]
    assert client.patch(f"/api/flights/{info['id']}", json={"notes": "Windy"}).status_code == 204
    assert client.get("/api/flights").json()[0]["notes"] == "Windy"
    assert client.delete(f"/api/flights/{info['id']}").status_code == 204 and client.get("/api/flights").json() == []
    assert client.get(f"/api/flights/{info['id']}/data").status_code == 404
    refused = client.post("/api/flights", files={"file": ("cat.jpg", b"\xff\xd8 not a flight")})
    assert 400 <= refused.status_code < 500 and "neither a recording" in refused.json()["detail"]


def test_gains_and_checklist(client, station):
    gains = {"kp": 1.0, "ki": 0.1, "kd": 0.2}
    assert client.put("/api/gains/Windy%20day", json={"x": gains, "y": gains}).status_code == 204
    assert client.put("/api/gains/Broken", json={"x": gains, "y": {"kp": -1}}).status_code >= 400
    assert [kept["name"] for kept in station.gains.view()["sets"]] == ["Windy day"]
    assert client.delete("/api/gains/Windy%20day").status_code == 204 and client.delete("/api/gains/Windy%20day").status_code == 404
    assert client.put("/api/checklist", json={"items": ["Igniter in", "Igniter in", "  "]}).status_code == 204
    item, = station.checks.view()["manual"]
    assert client.post(f"/api/checklist/{item['id']}", json={"done": True}).status_code == 204
    assert client.post("/api/override", json={"ids": [item["id"]], "on": True}).status_code == 204
    assert client.post("/api/override", json={"ids": ["none"], "on": True}).status_code == 404
    assert station.checks.view()["manual"][0]["done"] and client.post("/api/checklist/none", json={"done": True}).status_code == 404


# --- the live feed ------------------------------------------------------------------------------------------------------------


class Page:
    """What a browser knows of the station."""

    def __init__(self, socket) -> None:
        self.socket, self.state, self.rows, self.events, self.frames, self.sessions = socket, {}, {"fast": [], "slow": []}, [], [], []

    def until(self, what, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while not what():
            assert time.monotonic() < deadline, "waited in vain"
            message = self.socket.receive()
            if message.get("bytes"):
                header, columns = decode(message["bytes"])
                assert header["session"] == self.sessions[-1]
                self.rows[header["table"]].append(columns)
                continue
            news = json.loads(message["text"])
            match news["type"]:
                case "session":
                    self.sessions.append(news["session"])
                    self.rows = {"fast": [], "slow": []}
                case "state":
                    self.state |= news["state"]
                case "events":
                    self.events += news["rows"]
                case "frames":
                    self.frames += news["rows"]


def test_live(client, station):
    connect(station)
    with client.websocket_connect("/api/live", headers={"host": "127.0.0.1:8100", "origin": HOST}) as socket:
        page = Page(socket)
        page.until(lambda: page.state.get("board", {}).get("phase") == "IDLE" and len(page.rows["fast"]) > 5)
        assert station.viewers == 1 and not page.frames
        t = np.concatenate([rows["t"] for rows in page.rows["fast"]])
        assert (np.diff(t) > 0).all()       # every row once, in order

        socket.send_json({"frames": True})
        page.until(lambda: len(page.frames) > 20)
        numbers = [row["n"] for row in page.frames]
        assert numbers == sorted(set(numbers))

        socket.send_text("no json")
        socket.send_json({"jog": ["x", None]})
        socket.send_json({"jog": [2, -1]})      # while the nozzle is dragged
        page.until(lambda: page.state["board"]["gimbal"] == [2, -1])

        station.command("arm", {"confirm": "ARM"})
        page.until(lambda: any(event["text"] == "Armed" for event in page.events) and page.state["board"]["armed"])
        socket.send_json({"jog": [0, 0]})       # refused without a word; the page has locked the pad anyway
        page.until(lambda: page.state["can"]["jog"] is not None)

        station.connect_sim()
        page.until(lambda: len(page.sessions) == 2 and page.rows["fast"])
    wait(station, lambda: station.viewers == 0)
