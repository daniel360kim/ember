"""LogStore chunk reassembly, gap detection and CRC verification. No Qt."""

import zlib

import pytest

from ember_proto import messages as m
from ember_gs.core.log_store import LogStore

DATA = bytes(range(256)) * 3  # 768 B -> 37 chunks of <=21


def chunks_for(index: int, data: bytes):
    out = []
    for seq in range(0, (len(data) + m.LOG_CHUNK_DATA - 1) // m.LOG_CHUNK_DATA):
        out.append(m.LogChunk(index=index, seq=seq,
                              data=data[seq * m.LOG_CHUNK_DATA:(seq + 1) * m.LOG_CHUNK_DATA]))
    return out


def crc(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def test_reassembly_in_order():
    store = LogStore()
    store.on_log_info(m.LogInfo(index=1, size_bytes=len(DATA), name="f.bin"))
    dl = store.start_download(1)
    for c in chunks_for(1, DATA):
        store.on_log_chunk(c)
    store.on_log_end(m.LogEnd(index=1, crc32=crc(DATA)))
    assert dl.complete
    assert dl.assemble() == DATA
    assert dl.crc_ok is True
    assert dl.gaps == []


def test_out_of_order_chunks_ok():
    store = LogStore()
    store.start_download(0)
    for c in reversed(chunks_for(0, DATA)):
        store.on_log_chunk(c)
    dl = store.on_log_end(m.LogEnd(index=0, crc32=crc(DATA)))
    assert dl.complete
    assert dl.assemble() == DATA


def test_gap_detection():
    store = LogStore()
    dl = store.start_download(0)
    cs = chunks_for(0, DATA)
    for c in cs:
        if c.seq != 5:
            store.on_log_chunk(c)
    assert dl.gaps == [5]
    end = store.on_log_end(m.LogEnd(index=0, crc32=crc(DATA)))
    assert not end.complete
    assert dl.crc_ok is None  # can't judge CRC with a hole
    with pytest.raises(ValueError):
        dl.assemble()


def test_crc_mismatch_detected():
    store = LogStore()
    dl = store.start_download(0)
    for c in chunks_for(0, DATA):
        store.on_log_chunk(c)
    store.on_log_end(m.LogEnd(index=0, crc32=crc(DATA) ^ 0xDEAD))
    assert dl.crc_ok is False
    assert not dl.complete


def test_unsolicited_chunks_tracked():
    store = LogStore()
    dl = store.on_log_chunk(m.LogChunk(index=9, seq=0, data=b"abc"))
    assert dl is not None
    assert store.downloads[9].bytes_received == 3


def _record(seq: int, alt_cm: int = 0) -> bytes:
    import struct

    return struct.pack(
        "<HHI3h3h3hfhihhhBB",
        0x4C45, seq, seq * 5000,
        1, 2, 3, 4, 5, 6, 7, 8, 9,
        101325.0, 2200, alt_cm, -150, 275, -320, 2, 0x05)


def test_decode_records():
    from ember_gs.core.log_store import RECORD_DTYPE, decode_records

    assert RECORD_DTYPE.itemsize == 44
    raw = b"".join(_record(s, alt_cm=s * 10) for s in range(5))
    arr = decode_records(raw)
    assert len(arr) == 5
    assert list(arr["seq"]) == [0, 1, 2, 3, 4]
    assert arr["alt_cm"][3] == 30
    assert arr["gimbal_cmd_x_cdeg"][0] == -150
    assert list(arr["q_xyz"][0]) == [7, 8, 9]
    assert abs(arr["press_pa"][0] - 101325.0) < 1.0


def test_decode_resyncs_over_torn_bytes():
    from ember_gs.core.log_store import decode_records

    raw = _record(0) + b"\x00\x01\x02garbage" + _record(1) + _record(2)[:20]
    arr = decode_records(raw)
    assert list(arr["seq"]) == [0, 1]  # partial trailing record dropped


def test_decode_via_download():
    store = LogStore()
    dl = store.start_download(0)
    raw = b"".join(_record(s) for s in range(3))
    for c in chunks_for(0, raw):
        store.on_log_chunk(c)
    arr = dl.decode()
    assert len(arr) == 3
