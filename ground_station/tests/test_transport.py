"""Serial ports: what is told when one cannot be opened, and that a pulled cable is noticed. And the start of the program."""

from __future__ import annotations

import socket
import struct

import pytest
import serial

from ember_gs import main as main_module
from ember_gs.core import transport
from ember_gs.core.transport import ReplayTransport, SerialTransport, TransportError
from ember_proto.framing import encode_frame


@pytest.mark.parametrize("error, needle", [
    ("could not open port 'COM5': PermissionError(13, 'Access is denied.', None, 5)", "in use by another program"),
    ("[Errno 16] could not open port /dev/cu.usbmodem1: [Errno 16] Resource busy", "in use by another program"),
    ("could not open port 'COM9': FileNotFoundError(2, 'The system cannot find the file specified.', None, 2)", "is not there"),
    ("something new", "something new"),
])
def test_why_a_port_does_not_open(monkeypatch, error, needle):
    def fail(*_, **__):
        raise serial.SerialException(error)

    monkeypatch.setattr(transport.serial, "Serial", fail)
    with pytest.raises(TransportError, match=needle):
        SerialTransport("COM5")


class Quiet:
    """A port that has gone but goes on reading nothing, as on a Mac."""

    in_waiting = 0

    def __init__(self, *_, **__) -> None: ...

    def read(self, _: int) -> bytes:
        return b""

    def close(self) -> None: ...


def test_a_pulled_cable_is_noticed(monkeypatch, tmp_path):
    clock = [100.0]
    present = [True]
    monkeypatch.setattr(transport.serial, "Serial", Quiet)
    monkeypatch.setattr(transport.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(transport.os.path, "exists", lambda _: present[0])
    monkeypatch.setattr(transport, "is_present", lambda _: present[0])
    port = SerialTransport("/dev/cu.usbmodem1")
    clock[0] += 2.0
    assert port.read() == b""
    present[0] = False
    assert port.read() == b""       # it does not look every time
    clock[0] += 2.0
    with pytest.raises(TransportError, match="has been unplugged"):
        port.read()


@pytest.mark.parametrize("last", [1000, 1001, 1003, 2002, 4004])
def test_a_replay_reaches_its_last_frame(tmp_path, last):
    """1001 / 1000 * 1000 is a little less than 1001, and the frame that says how a flight ended was left out."""
    frames = [encode_frame(0x10, b"a"), encode_frame(0x10, b"b")]
    path = tmp_path / "short.embr"
    path.write_bytes(b"".join(struct.pack("<IH", at, len(frame)) + frame for at, frame in zip((0, last), frames)))
    replay = ReplayTransport(path, 1000)
    assert b"".join(replay.read() for _ in range(5)) == b"".join(frames)
    assert replay.ended and replay.time == replay.duration


def test_the_next_free_port_is_taken():
    with main_module.listen(None) as first, main_module.listen(None) as second:
        assert first.getsockname()[1] != second.getsockname()[1]
        with pytest.raises(OSError, match="is in use"):
            main_module.listen(first.getsockname()[1])
        with socket.create_connection(first.getsockname(), 1):
            pass


def test_smoke(capsys):
    assert main_module.main(["--smoke"]) == 0
    assert "In order" in capsys.readouterr().out
