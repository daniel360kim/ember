"""Recordings and SD logs as the same columns, also when they are damaged."""

from __future__ import annotations

import numpy as np
import pytest

from ember_gs.core import flights
from ember_gs.core.flights import Library, NotAFlight, csv_rows, read
from ember_gs.core.recording import Recorder, read_frames
from ember_gs_sim.board import SimBoard, _earlier_flight
from ember_proto import messages as m
from ember_proto.framing import encode_frame

SIZE = flights.SD_RECORD.itemsize


@pytest.fixture(scope="module")
def log() -> bytes:
    """A whole flight, as the board writes it to its card."""
    return _earlier_flight()


@pytest.fixture(scope="module")
def recording(tmp_path_factory) -> bytes:
    """Some seconds on the bench, with a restart."""
    recorder = Recorder(tmp_path_factory.mktemp("rec"))
    board = SimBoard()
    frames = []
    for part in range(2):
        if part:
            board.restart()
        frames += [frame for _ in range(300) for frame in _frames(board.advance(0.02))]
    recorder.write(frames[0])
    data = b"".join(int(20 * k / 3).to_bytes(4, "little") + len(frame).to_bytes(2, "little") + frame for k, frame in enumerate(frames))
    assert recorder.close().stat().st_size == 6 + len(frames[0])
    return data


def _frames(data: bytes) -> list[bytes]:
    from ember_proto.framing import FrameParser

    return [frame.raw for frame in FrameParser().feed(data)]


def test_sd_log(log):
    flight = read(log)
    assert flight.problems == []
    assert [phase["phase"] for phase in flight.phases][:3] == ["ARMED", "BOOST", "COAST"]
    figures = flight.figures()
    assert figures["flew"] and figures["highest"] > 50 and figures["fastest"] > 20
    assert set(flight.columns) >= {"t", "altitude", "climb", "tilt", "lean_x", "gimbal_x", "pressure", "temperature", "qw"}
    assert len({len(values) for values in flight.columns.values()}) == 1


@pytest.mark.parametrize("offset", [4, 5, 7])      # in the time of one record
def test_flipped_time_costs_one_record(log, offset):
    data = bytearray(log)
    data[5000 * SIZE + offset] ^= 0x90
    flight = read(bytes(data))
    assert len(flight.columns["t"]) >= len(log) // SIZE - 1
    assert flight.figures()["highest"] == read(log).figures()["highest"]


def test_flipped_time_at_the_beginning(log):
    data = bytearray(log)
    data[7] ^= 0x90
    assert len(read(bytes(data)).columns["t"]) == len(log) // SIZE - 1


def test_flipped_number_is_no_lost_record(log):
    data = bytearray(log)
    data[3000 * SIZE + 2] ^= 0x41
    assert read(bytes(data)).problems == []


def test_torn_bytes_in_the_middle(log):
    flight = read(log[:1000 * SIZE + 7] + log[1000 * SIZE + 20:])
    assert len(flight.columns["t"]) >= len(log) // SIZE - 2
    assert any("damaged bytes" in problem for problem in flight.problems)


def test_cut_off_log_says_so(log):
    flight = read(log[:2000 * SIZE + 11])
    assert len(flight.columns["t"]) == 2000
    assert flight.problems == ["The file ends in the middle of a record, so the end of the flight may be missing"]


def test_older_log_behind_the_end_is_left_out(log):
    old = bytearray(log[:3000 * SIZE])
    records = np.frombuffer(old, flights.SD_RECORD).copy()
    records["t_us"] += 900_000_000
    flight = read(log[:2000 * SIZE] + records.tobytes() + b"\0" * 777)
    assert len(flight.columns["t"]) == 2000
    assert any("not closed properly" in problem for problem in flight.problems) and not any("ends in the middle" in problem for problem in flight.problems)


def test_missing_records_are_counted(log):
    assert read(log[:1000 * SIZE] + log[1100 * SIZE:]).problems[0].startswith("100 of ")


def test_recording_with_a_restart(recording):
    flight = read(recording)
    assert flight.problems == ["The board started again 1 time during the recording"]
    assert (np.diff(flight.columns["t"]) >= 0).all() and np.isfinite(flight.columns["battery"]).any()


def test_damaged_recording(recording):
    damaged = bytearray(recording)
    damaged[len(damaged) // 2] ^= 0xFF
    flight = read(bytes(damaged[:-5]))
    assert "damaged place" in flight.problems[0]
    assert len(read_frames(bytes(damaged))[0]) >= len(read_frames(recording)[0]) - 2


@pytest.mark.parametrize("data", [b"", b"x", b"hello " * 100, b"\x45\x4c", b"\x00" * 500])
def test_other_files_are_refused(data):
    with pytest.raises(NotAFlight):
        read(data)


def test_nothing_but_commands_is_no_flight():
    frame = encode_frame(int(m.CmdPing.TYPE), b"")
    with pytest.raises(NotAFlight, match="no telemetry"):
        read(b"\0\0\0\0" + len(frame).to_bytes(2, "little") + frame)


def test_csv_has_names_and_units(log):
    lines = "".join(csv_rows(read(log[:3000 * SIZE]))).splitlines()
    assert lines[0].startswith("t (s),altitude (m),climb (m/s),tilt (deg)") and len(lines) == 3001
    assert not any("nan" in line for line in lines)


# --- the folder -------------------------------------------------------------------------------------------------------------


def test_library(tmp_path, log):
    library = Library(tmp_path / "flights")
    assert library.list() == []
    first = library.import_file("My best flight.bin", log)
    assert library.import_file("again.bin", log) == first      # the same one
    info = library.info(first)
    assert (info["name"], info["kind"], info["simulated"], info["flew"]) == ("My_best_flight", "sd", False, True)
    assert library.change(first, name="  Best  ", notes="Windy")["name"] == "Best"
    assert Library(library.folder).info(first)["notes"] == "Windy"
    real, simulated = library.add_log("flight003.bin", log), library.add_log("flight003.bin", log, simulated=True)
    assert real != simulated and library.info(simulated)["simulated"] and not library.info(real)["simulated"]
    assert library.find_log("flight003.bin", len(log)) == real and library.find_log("flight003.bin", len(log), simulated=True) == simulated
    assert library.info(real)["name"] == library.info(simulated)["name"] == "Log of flight003"
    library.remove(first)
    assert {entry["id"] for entry in library.list()} == {real, simulated} and len(list(library.folder.iterdir())) == 4


@pytest.mark.parametrize("name", ["../secret.bin", "none.bin", "", "notes.json"])
def test_only_flights_can_be_named(tmp_path, name):
    (tmp_path / "secret.bin").write_bytes(b"x")
    (tmp_path / "flights").mkdir()
    (tmp_path / "flights" / "notes.json").write_text("{}")
    with pytest.raises(KeyError):
        Library(tmp_path / "flights").path(name)


def test_a_file_that_cannot_be_read_is_listed_with_its_problem(tmp_path):
    (tmp_path / "broken.bin").write_bytes(b"\x45\x4c nothing")
    assert Library(tmp_path).list()[0]["problems"] == ["The file holds no record of the flight computer."]
