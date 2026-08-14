"""Recorder writes .embr files that ReplayTransport plays back. No Qt."""

import struct
import time

from ember_proto.framing import FrameParser, encode_frame
from ember_gs.core.recorder import Recorder
from ember_gs.core.replay_transport import ReplayTransport, load_embr

FRAMES = [
    encode_frame(0x10, bytes(24)),
    encode_frame(0x11, bytes(22)),
    encode_frame(0x40, b"\x20\x00"),
]


def _record(tmp_path):
    path = tmp_path / "session.embr"
    rec = Recorder()
    rec.start(path)
    for raw in FRAMES:
        rec.on_frame(raw)
    rec.stop()
    return path


def test_recorder_file_format(tmp_path):
    path = _record(tmp_path)
    records = load_embr(path)
    assert [r[1] for r in records] == FRAMES
    # timestamps monotonic non-decreasing
    ts = [r[0] for r in records]
    assert ts == sorted(ts)


def test_recorder_inactive_writes_nothing(tmp_path):
    rec = Recorder()
    rec.on_frame(FRAMES[0])  # not started: no crash, nothing recorded
    assert rec.frames_written == 0
    assert not rec.active


def test_replay_yields_all_frames(tmp_path):
    path = _record(tmp_path)
    replay = ReplayTransport(path)
    parser = FrameParser()
    frames = []
    deadline = time.monotonic() + 2.0
    while not replay.finished and time.monotonic() < deadline:
        frames += parser.feed(replay.read())
    assert [f.raw for f in frames] == FRAMES
    assert replay.read() == b""  # idles at EOF


def test_replay_preserves_timing(tmp_path):
    path = tmp_path / "timed.embr"
    with open(path, "wb") as f:
        for t_ms, raw in [(0, FRAMES[0]), (150, FRAMES[1])]:
            f.write(struct.pack("<IH", t_ms, len(raw)) + raw)
    replay = ReplayTransport(path)
    parser = FrameParser()
    t_start = time.monotonic()
    seen = []
    while len(seen) < 2 and time.monotonic() - t_start < 2.0:
        for frame in parser.feed(replay.read()):
            seen.append((time.monotonic() - t_start, frame))
    assert len(seen) == 2
    assert seen[1][0] >= 0.14  # second frame held back ~150 ms


def test_truncated_file_rejected(tmp_path):
    path = tmp_path / "bad.embr"
    raw = FRAMES[0]
    path.write_bytes(struct.pack("<IH", 0, len(raw)) + raw[:-3])
    import pytest

    from ember_gs.core.transport import TransportError

    with pytest.raises(TransportError):
        load_embr(path)
