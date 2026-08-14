"""SerialTransport must detect a silently-dead port (macOS unplug quirk).

After USB removal the stale fd reads b"" forever without raising, so read()
probes the device node and raises TransportError to trigger reconnect.
"""

import pytest

import ember_gs.core.transport as tr


class FakeSerial:
    def __init__(self, **kwargs):
        self.baudrate = kwargs.get("baudrate", 115200)
        self.in_waiting = 0

    def read(self, n):
        return b""

    def close(self):
        pass


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setattr(tr.serial, "Serial", FakeSerial)
    return tr.SerialTransport("/dev/cu.fake-ember")


def test_unplugged_port_raises(transport, monkeypatch):
    monkeypatch.setattr(tr.os.path, "exists", lambda p: False)
    transport._last_probe = -1.0  # force the (rate-limited) probe to run now
    with pytest.raises(tr.TransportError, match="disappeared"):
        transport.read()


def test_quiet_but_present_port_reads_empty(transport, monkeypatch):
    monkeypatch.setattr(tr.os.path, "exists", lambda p: True)
    transport._last_probe = -1.0
    assert transport.read() == b""


def test_probe_is_rate_limited(transport, monkeypatch):
    calls = []
    monkeypatch.setattr(tr.os.path, "exists", lambda p: calls.append(p) or True)
    transport._last_probe = -1.0
    transport.read()   # probes
    transport.read()   # within 0.5 s: must not probe again
    assert len(calls) == 1
