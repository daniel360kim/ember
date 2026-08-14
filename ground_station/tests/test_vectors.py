"""Validate every golden vector in shared/test_vectors.json.

bytes -> parse -> decode -> field match -> re-encode byte-identical.
"""

import json
from pathlib import Path

import pytest

from ember_proto import messages as m
from ember_proto.framing import FrameParser, encode_frame

VECTORS_PATH = Path(__file__).resolve().parent.parent / "shared" / "test_vectors.json"
VECTORS = json.loads(VECTORS_PATH.read_text())

# Known typo in the shared JSON metadata: the "arm" vector's decimal magic is
# 1095978273 (0x41534D21), but its own hex bytes and protocol.h's ARM_MAGIC
# are 0x41524D21 = 1095912737. The frame bytes are the wire authority, so we
# override the expected field value here rather than edit the shared file.
FIELD_OVERRIDES = {("arm", "magic"): m.ARM_MAGIC}


def test_protocol_version_matches():
    assert VECTORS["protocol_version"] == m.PROTOCOL_VERSION


@pytest.mark.parametrize("vec", VECTORS["vectors"], ids=lambda v: v["name"])
def test_vector(vec):
    raw = bytes.fromhex(vec["hex"])

    # Parse the raw frame.
    parser = FrameParser()
    frames = parser.feed(raw)
    assert len(frames) == 1, "vector must decode to exactly one frame"
    assert parser.crc_errors == parser.version_errors == parser.length_errors == 0
    frame = frames[0]
    assert frame.type == vec["type"]

    # Decode payload and compare each named field.
    msg = m.decode(frame.type, frame.payload)
    for name, expected in vec["fields"].items():
        expected = FIELD_OVERRIDES.get((vec["name"], name), expected)
        actual = getattr(msg, name)
        if isinstance(expected, list):
            assert list(actual) == expected, name
        elif isinstance(expected, float):
            assert actual == pytest.approx(expected), name
        else:
            assert actual == expected, name

    # Re-encode: byte-identical.
    assert encode_frame(frame.type, msg.pack()) == raw
