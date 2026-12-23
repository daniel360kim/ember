"""What other web pages and other people can do to a server on this computer: nothing."""

import socket

import httpx
import pytest
from starlette.testclient import TestClient
from studio_support import ADDRESS, serving
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from ember_sim.studio import security
from ember_sim.studio.app import create_app

PAGE = {"accept": "text/html"}


@pytest.fixture
def port(app):
    with serving(app) as port:
        yield port


def test_only_this_address_is_served(port):
    url = f"http://127.0.0.1:{port}/api/runs"
    # 9000 is the near end of an SSH tunnel, or a development server in front of this one.
    for host in (f"127.0.0.1:{port}", f"localhost:{port}", "LOCALHOST:9000", f"[::1]:{port}", "localhost"):
        assert httpx.get(url, headers={"host": host}).status_code == 200, host
        assert httpx.get(url, headers={"host": host, "origin": f"http://{host}"}).status_code == 200, host
    for host in ("evil.example", f"evil.example:{port}", f"localhost.evil.example:{port}", f"evil@localhost:{port}", "127.0.0.1.nip.io", "192.168.1.5", ""):
        r = httpx.get(url, headers={"host": host})
        assert r.status_code == 403, host


def test_other_pages_cannot_send_requests(port, workspace, vehicle):
    url = f"http://127.0.0.1:{port}"
    for origin in ("http://evil.example", "null", f"http://localhost:{port}", "http://127.0.0.1:3000", "file://", ""):
        headers = {"origin": origin}
        assert httpx.post(url + "/api/vehicles", json={"spec": vehicle}, headers=headers).status_code == 403, origin
        assert httpx.get(url + "/", headers=headers).status_code == 403, origin
    for site in ("cross-site", "same-site"):  # an <img> or <script> tag
        assert httpx.get(url + "/api/runs", headers={"sec-fetch-site": site, "sec-fetch-mode": "no-cors"}).status_code == 403
    assert workspace.files("vehicles") == {}
    link = {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate"}
    assert httpx.get(url + "/api/runs", headers=link).status_code == 200  # following a link is fine
    assert httpx.post(url + "/api/vehicles", json={"spec": vehicle}, headers={"origin": url, "sec-fetch-site": "same-origin"}).status_code == 201


def test_sockets_are_checked_before_they_open(port):
    def handshake(host, origin):
        address = socket.create_connection(("127.0.0.1", port))  # where a rebound domain would lead
        return connect(f"ws://{host}/api/ws", sock=address, origin=origin)

    here = f"127.0.0.1:{port}"
    for host, origin in ((here, "http://evil.example"), (here, "null"), ("evil.example", None), ("evil.example", "http://evil.example")):
        with pytest.raises(InvalidStatus) as e, handshake(host, origin):
            pass
        assert e.value.response.status_code == 403
    with handshake(here, f"http://{here}"), handshake(here, None):
        pass


def test_token_when_listening_on_the_network(workspace):
    with serving(create_app(workspace, token="secret")) as port:
        url = f"http://192.168.1.20:{port}"  # any name will do; the token is what counts
        with httpx.Client(headers={"host": f"192.168.1.20:{port}"}, base_url=f"http://127.0.0.1:{port}") as c:
            assert c.get("/api/runs").status_code == 401
            r = c.get("/", headers=PAGE)
            assert r.status_code == 401 and "ember studio" in r.text
            assert c.get("/?token=guess").status_code == 401
            r = c.get("/runs/x?tab=log&token=secret", headers=PAGE)
            assert r.status_code == 303 and r.headers["location"] == f"{url}/runs/x?tab=log"  # out of the address bar
            cookie = r.headers["set-cookie"]
            assert "HttpOnly" in cookie and "SameSite=lax" in cookie
            c.headers["cookie"] = cookie.partition(";")[0]
            assert c.get("/api/runs").status_code == 200
            assert c.get("/api/runs", headers={"origin": "http://evil.example"}).status_code == 403  # even with the cookie
            assert c.get("/api/runs", headers={"cookie": f"{security.COOKIE}=guess"}).status_code == 401
        assert httpx.get(f"http://127.0.0.1:{port}/api/runs?token=secret").status_code == 200  # for scripts

        live = f"ws://127.0.0.1:{port}/api/ws"
        with pytest.raises(InvalidStatus) as e, connect(live):
            pass
        assert e.value.response.status_code == 403
        with connect(live, additional_headers={"Cookie": f"{security.COOKIE}=secret"}):
            pass


def test_size_limit(app, monkeypatch, vehicle):
    monkeypatch.setattr(security.BodyLimit.__init__, "__defaults__", (10_000,))
    with TestClient(app, base_url=ADDRESS) as client:
        assert client.post("/api/vehicles", json={"spec": vehicle}).status_code == 201
        vehicle = {**vehicle, "description": "x" * 10_000}
        r = client.post("/api/vehicles", json={"spec": vehicle})
        assert r.status_code == 413 and "larger than" in r.json()["detail"]

        def unannounced():
            for _ in range(20):
                yield b"x" * 1000

        r = client.post("/api/vehicles", content=unannounced(), headers={"content-type": "application/json"})
        assert r.status_code == 413


def test_answers_are_not_reinterpreted(client):
    assert client.get("/api/runs").headers["x-content-type-options"] == "nosniff"
