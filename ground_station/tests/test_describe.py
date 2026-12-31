"""Every message of the protocol has words, and none of them breaks the list."""

from __future__ import annotations

import pytest

from ember_gs.core.describe import describe, name_of
from ember_proto import messages as m


@pytest.mark.parametrize("kind", list(m.MsgType))
def test_every_message(kind):
    example = next((cls() for cls in vars(m).values() if isinstance(cls, type) and getattr(cls, "TYPE", None) == kind), None)
    if example is not None:
        assert describe(int(kind), example.pack()) not in ("", "Not understood")
    assert name_of(int(kind)) == kind.name


@pytest.mark.parametrize("message, text", [
    (m.CmdCalSet(m.SERVO_J6, 93.5, 4.8, -1.0, 6500, 12200), "J6: center 93.5°, ratio 4.8, direction -1, limits 65° to 122°"),
    (m.CalData(m.SERVO_DEPLOY, m.STORED, 25.0, 140.0, 0.0, 1000, 15000), "parachute: stowed 25°, released 140°, limits 10° to 150°, stored"),
    (m.MountData(m.MOUNT_POLAR, 0, 5.0, 400.0), "polar, limit 5°, turns 400°/s, not stored"),
    (m.CmdServoRaw(m.SERVO_J7, 9650), "J7 to 96.50°"),
    (m.CmdTestRun(8), "Nozzle"),
    (m.TestResult(0, m.TestVerdict.FAIL, "no answer"), "Barometer: FAIL no answer"),
    (m.Ack(m.MsgType.CMD_ARM, m.AckStatus.WRONG_STATE), "ARM: WRONG_STATE"),
])
def test_in_words(message, text):
    assert describe(int(message.TYPE), message.pack()) == text


def test_what_is_not_known():
    assert describe(0x7E, b"\x01") == "Not understood" and name_of(0x7E) == "0x7E"
