"""Recordings of the Ember rocket. The writer is the firmware's own code, the frames are those both sides test against."""

import json
import math
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ember_sim.core.constants import G0
from ember_sim.deploy.firmware import find_firmware
from ember_sim.deploy.native import compile_cpp, find_compiler
from ember_sim.sysid.ember_records import read_sd_log, read_telemetry
from ember_sim.sysid.flightlog import read_log
from ember_sim.sysid.quantities import NotALog


@pytest.fixture(scope="module")
def firmware():
    return find_firmware()


@pytest.fixture(scope="module")
def written(tmp_path_factory, firmware):
    """Readings, and the files the flight computer and the ground station would make of them."""
    if find_compiler() is None:
        pytest.skip("no C++ compiler")
    folder, source = tmp_path_factory.mktemp("records"), firmware / "src"
    header, driver = (source / "log" / "sd_logger.h").read_text(), (source / "drivers" / "lsm6dsr.h").read_text()
    record = re.search(r"#pragma pack\(push, 1\).*?#pragma pack\(pop\)", header, re.DOTALL)[0]
    accel = float(re.search(r"kAccelMps2PerLsb = ([\d.e-]+)f", driver)[1]) * G0
    gyro = math.radians(float(re.search(r"kGyroRpsPerLsb = ([\d.e-]+)f", driver)[1]))
    (folder / "log_record.h").write_text(f"#include <cstdint>\n#define ACCEL_MPS2_PER_LSB {accel!r}\n#define GYRO_RPS_PER_LSB {gyro!r}\n{record}\n")
    program = compile_cpp([Path(__file__).with_name("records.cpp"), source / "comms" / "frame.cpp", source / "comms" / "crc16.cpp"], folder / "records",
                          include=(folder, source, firmware / "include"), flags=("-std=c++17",))
    rng, n = np.random.default_rng(0), 2000
    quat = rng.standard_normal((n, 4))
    readings = np.column_stack([
        1e-3 * np.arange(n), rng.uniform(-100, 100, (n, 3)), rng.uniform(-30, 30, (n, 3)), quat / np.linalg.norm(quat, axis=1, keepdims=True),
        rng.uniform(9e4, 1e5, n), rng.uniform(-10, 500, n), rng.uniform(-5, 5, (n, 2)),
    ])
    (folder / "readings").write_bytes(readings.tobytes())
    subprocess.run([str(program), "readings", "flight000.bin", "ember.embr"], cwd=folder, check=True)
    return readings, folder


def check_shared(signals, readings, every=1):
    """Quantities that both recordings hold."""
    quat = readings[::every, 7:11]
    for k, axis in enumerate("xyz"):
        np.testing.assert_allclose(signals[f"specific_force.{axis}"][1], readings[::every, 1 + k], atol=0.6 * 0.488e-3 * G0)
        np.testing.assert_allclose(signals[f"quaternion.{axis}"][1], np.sign(quat[:, 0]) * quat[:, 1 + k], atol=1e-4)
    np.testing.assert_allclose(signals["quaternion.w"][1] ** 2, quat[:, 0] ** 2, atol=2e-4)
    np.testing.assert_allclose(signals["gimbal_command.x"][1], -np.radians(readings[::every, 13]), atol=2e-4)
    np.testing.assert_allclose(signals["gimbal_command.y"][1], np.radians(readings[::every, 14]), atol=2e-4)


def test_what_the_flight_computer_logs_is_what_we_read(written):
    readings, folder = written
    log = read_sd_log((folder / "flight000.bin").read_bytes())
    check_shared(log.signals, readings)
    for k, axis in enumerate("xyz"):
        np.testing.assert_allclose(log.signals[f"omega.{axis}"][1], readings[:, 4 + k], atol=math.radians(0.07))
    np.testing.assert_allclose(log.signals["pressure"][1], readings[:, 11], rtol=1e-6)
    np.testing.assert_allclose(log.signals["pressure"][0] - log.signals["pressure"][0][0], readings[:, 0], atol=2e-6)      # although the clock wraps
    assert [name for name, _ in log.states] == ["ARMED", "BOOST"] and log.states[1][1] - log.states[0][1] == pytest.approx(0.5, abs=2e-3)
    assert log.notes == []


def test_what_the_radio_sends_is_what_we_read(written):
    readings, folder = written
    log = read_telemetry((folder / "ember.embr").read_bytes())
    check_shared(log.signals, readings)
    for k, axis in enumerate("xyz"):
        np.testing.assert_allclose(log.signals[f"omega.{axis}"][1], readings[:, 4 + k], atol=math.radians(0.07))
    np.testing.assert_allclose(log.signals["altitude"][1], readings[:, 12], atol=0.1)
    assert log.notes == []


def test_golden_frames(firmware):
    """The frames in ground_station/shared, against which firmware and ground station are tested."""
    vectors = {v["name"]: v for v in json.loads((firmware.parents[1] / "ground_station" / "shared" / "test_vectors.json").read_text())["vectors"]}
    data = b"".join(struct.pack("<IH", 0, len(raw)) + raw for name in ("ping", "telem_fast", "telem_fast", "telem_imu") for raw in [bytes.fromhex(vectors[name]["hex"])])
    signals = read_telemetry(data).signals
    sent = vectors["telem_fast"]["fields"]
    assert signals["altitude"][0][0] == pytest.approx(1e-3 * sent["t_ms"]) and signals["altitude"][1][0] == pytest.approx(0.1 * sent["alt_dm"])
    assert signals["omega.y"][1][0] == pytest.approx(math.radians(0.061 * sent["gyro"][1]))
    assert signals["quaternion.z"][1][0] == pytest.approx(sent["q_xyz"][2] / 32767)
    assert signals["gimbal_command.x"][1][0] == pytest.approx(math.radians(1.5)) and signals["gimbal_command.y"][1][0] == pytest.approx(math.radians(2.75))


def test_damaged_logs(written):
    _, folder = written
    data = (folder / "flight000.bin").read_bytes()
    size = 44
    torn = data[:10 * size] + b"\x00\x01EL garbage" + data[10 * size:500 * size] + data[503 * size:1000 * size + 7]
    log = read_sd_log(torn)
    assert len(log.signals["pressure"][0]) == 997 and [note.text for note in log.notes] == ["3 of 1000 records are missing"]
    # The power went before the file was cut to its length: behind the log follows an older one.
    older = np.frombuffer(data, np.uint8).copy()
    records = older.reshape(-1, size)
    records[:, 4:8] = np.frombuffer(np.arange(100_000_000, 100_000_000 + len(records) * 1000, 1000, dtype="<u4").tobytes(), np.uint8).reshape(-1, 4)
    log = read_sd_log(data[:800 * size] + b"\xff" * 13 + older.tobytes())
    assert len(log.signals["pressure"][0]) == 800 and [note.text for note in log.notes] == ["2000 records behind the end of the log belong to another recording"]
    assert len(read_sd_log(b"xx" + data + b"EL").signals["pressure"][0]) == 2000
    with pytest.raises(NotALog, match="no record"):
        read_sd_log(b"EL and nothing more")


def test_damaged_and_interrupted_telemetry(written):
    readings, folder = written
    data = (folder / "ember.embr").read_bytes()
    pair = 6 + 31 + 6 + 17
    broken = bytearray(data[:300 * pair])
    broken[10 * pair + 20] ^= 0xFF
    log = read_telemetry(bytes(broken[:-9]))
    assert len(log.signals["altitude"][0]) == 299 and "damaged" in [note.key for note in log.notes]
    # After a restart the clock of the flight computer begins again.
    log = read_telemetry(data[1500 * pair:] + data[:1000 * pair])
    assert len(log.signals["altitude"][0]) in (500, 1000) and any("restarted 1 times" in note.text for note in log.notes)


def test_files_are_recognised_by_their_content(written, tmp_path):
    _, folder = written
    for name in ("flight000.bin", "ember.embr"):
        copy = tmp_path / f"{name}.txt"
        copy.write_bytes((folder / name).read_bytes())
        log = read_log(copy, {"altitude": "altitude", "specific_force.z": "specific_force.z"}, liftoff=0.0)
        assert set(log.signals) == {"altitude", "specific_force.z"} and log.altimeter == "pad" and log.states
