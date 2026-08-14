"""Stream-robustness tests for FrameParser."""

from ember_proto.framing import FrameParser, encode_frame

PING = encode_frame(0x20)
STATUS = encode_frame(0x11, bytes(range(22)))


def test_split_at_every_byte_boundary():
    stream = STATUS + PING
    for cut in range(len(stream) + 1):
        parser = FrameParser()
        frames = parser.feed(stream[:cut]) + parser.feed(stream[cut:])
        assert [f.type for f in frames] == [0x11, 0x20], f"cut={cut}"


def test_byte_at_a_time():
    parser = FrameParser()
    frames = []
    for i in range(len(STATUS)):
        frames += parser.feed(STATUS[i : i + 1])
    assert [f.type for f in frames] == [0x11]


def test_garbage_then_frame_resync():
    parser = FrameParser()
    garbage = bytes([0x00, 0xEB, 0x55, 0xEB, 0x90][i % 5] for i in range(64))
    frames = parser.feed(garbage[:37] + PING + garbage[37:])
    assert [f.type for f in frames] == [0x20]


def test_back_to_back_frames():
    parser = FrameParser()
    frames = parser.feed(PING * 5 + STATUS * 3)
    assert [f.type for f in frames] == [0x20] * 5 + [0x11] * 3


def test_corrupted_then_good_recovery():
    bad = bytearray(STATUS)
    bad[10] ^= 0xA5  # corrupt payload -> CRC fail
    parser = FrameParser()
    frames = parser.feed(bytes(bad) + PING + STATUS)
    assert [f.type for f in frames] == [0x20, 0x11]
    assert parser.crc_errors >= 1


def test_sync_bytes_inside_payload():
    payload = bytes((0xEB, 0x90, 0xEB, 0x90, 0x00))
    frame = encode_frame(0x42, payload)
    parser = FrameParser()
    frames = parser.feed(frame + frame)
    assert [f.payload for f in frames] == [payload, payload]


def test_trailing_partial_sync_kept():
    # SYNC0 arriving at the end of one chunk, SYNC1 in the next.
    parser = FrameParser()
    assert parser.feed(b"\x00\x00\xeb") == []
    frames = parser.feed(b"\x90" + PING[2:])
    assert [f.type for f in frames] == [0x20]
