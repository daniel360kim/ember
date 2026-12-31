"""A station that talks to the simulated board, whose clock runs faster than ours."""

from __future__ import annotations

import threading
import time

import pytest

from ember_gs.core import station as station_module
from ember_gs.core.station import Station
from ember_gs.core.transport import SimTransport, TransportError


class QuickSim(SimTransport):
    speed = 6.0

    def read(self) -> bytes:
        time.sleep(0.005)
        if self._unplugged:
            raise TransportError("The simulated board has been unplugged")
        with self._lock:
            now = time.monotonic()
            passed, self._then = min(now - self._then, 0.2), now
            return self.board.advance(passed * self.speed)


@pytest.fixture
def quiet_ports(monkeypatch):
    """No test opens a port of this computer."""
    monkeypatch.setattr(station_module, "find_ports", lambda: [])


@pytest.fixture
def station(tmp_path, monkeypatch, quiet_ports):
    monkeypatch.setattr(station_module, "SimTransport", QuickSim)
    QuickSim.speed = 6.0
    station = Station(tmp_path)
    yield station
    station.close()
    assert not [thread for thread in threading.enumerate() if thread.name == "link"]


@pytest.fixture
def connected(station):
    """Not armed, and everything has been read that is asked at the beginning."""
    return connect(station)


def connect(station: Station, firmware: int = 2) -> Station:
    station.connect_sim(firmware)
    wait(station, lambda: station.board.phase == "IDLE" and station.gains.board["y"] is not None and station.servos.known != "unknown" and station.board.status)
    return station


def wait(station: Station, what, timeout: float = 15.0):
    """Until ``what`` is true. Fails otherwise."""
    with station.changed:
        deadline = time.monotonic() + timeout
        while not (value := what()):
            left = deadline - time.monotonic()
            assert left > 0, f"waited {timeout} s in vain; {station.board.phase}, {[event['text'] for event in station.events][-5:]}"
            station.changed.wait(min(left, 0.05))
        return value


def ok(station: Station, name: str, **args) -> str:
    result = station.command(name, args)
    assert result["ok"], result["message"]
    return result["message"]


def refused(station: Station, name: str, **args) -> str:
    result = station.command(name, args)
    assert not result["ok"], result["message"]
    return result["message"]


def texts(station: Station, kind: str | None = None) -> list[str]:
    return [event["text"] for event in station.events if kind in (None, event["kind"])]


def fly(station: Station) -> None:
    """Arm, launch, and stay until it has landed."""
    ok(station, "arm", confirm="ARM")
    QuickSim.speed = 25.0
    try:
        wait(station, lambda: station.board.status and station.board.status.log_state == 1)
        time.sleep(0.1)
        station.simulate({"launch": True})
        wait(station, lambda: station.board.phase == "LANDED", 40.0)
    finally:
        QuickSim.speed = 6.0
