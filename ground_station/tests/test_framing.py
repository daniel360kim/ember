import pytest

from ember_proto.errors import LengthError
from ember_proto.framing import (
    MAX_PAYLOAD,
    PROTOCOL_VERSION,
    Frame,
    FrameParser,
    encode_frame,
)

# Golden ping frame from shared/test_vectors.json
PING = bytes.fromhex("eb900020015bda")


def test_encode_ping_golden():
    assert encode_frame(0x20, version=1) == PING


def test_encode_with_payload_golden():
    arm = bytes.fromhex("eb90042101214d5241cfc4")
    assert encode_frame(0x21, bytes.fromhex("214d5241"), 1) == arm


def test_decode_roundtrip():
    parser = FrameParser()
    frames = parser.feed(encode_frame(0x33, b"hello"))
    assert frames == [Frame(type=0x33, payload=b"hello", version=PROTOCOL_VERSION)]
    assert parser.crc_errors == parser.length_errors == parser.version_errors == 0


def test_frame_raw_roundtrip():
    f = Frame(type=0x11, payload=b"\x01\x02")
    assert FrameParser().feed(f.raw) == [f]


def test_oversize_payload_rejected():
    with pytest.raises(LengthError):
        encode_frame(0x10, b"x" * (MAX_PAYLOAD + 1))


def test_bad_crc_counted_and_skipped():
    bad = bytearray(PING)
    bad[-1] ^= 0xFF
    parser = FrameParser()
    assert parser.feed(bytes(bad)) == []
    assert parser.crc_errors == 1


def test_both_versions_are_understood_and_others_counted():
    parser = FrameParser()
    assert [frame.version for frame in parser.feed(PING + encode_frame(0x20, version=2))] == [1, 2]
    assert parser.version_errors == 0 and parser.foreign is None
    assert parser.feed(encode_frame(0x20, version=3)) == []
    assert parser.version_errors == 1 and parser.foreign == 3


def test_oversize_length_field_resync():
    junk = bytes((0xEB, 0x90, 0xFF, 0x00, 0x01))
    parser = FrameParser()
    frames = parser.feed(junk + PING)
    assert [f.type for f in frames] == [0x20]
    assert parser.length_errors == 1
