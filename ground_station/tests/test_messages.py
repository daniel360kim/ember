"""Round-trip and error tests for every message dataclass."""

import math

import pytest

from ember_proto import messages as m
from ember_proto.errors import DecodeError, UnknownMessageError

SAMPLES = [
    m.TelemFast(t_ms=12345, q_xyz=(100, -200, 300), gyro=(-1, 2, -3),
                gimbal_x=-500, gimbal_y=500, alt_dm=987, state=3, flags=0b101),
    m.TelemImu(t_ms=55555, accel=(120, -80, 20100)),
    m.TelemStatus(t_ms=99, vbatt_mV=8200, v6_mV=6010, v5_mV=4990, v3_mV=3300,
                  temp_cC=2150, vz_cms=-320, alt_max_dm=1500, loop_us_max=850,
                  log_state=1, flags=m.FLAG_SD_OK),
    m.CmdPing(),
    m.CmdArm(),
    m.CmdArm(magic=0xDEADBEEF),
    m.CmdDisarm(),
    m.CmdDeployTest(),
    m.CmdStatusReq(),
    m.CmdPidSet(axis=1, kp=2.5, ki=0.125, kd=0.75),
    m.CmdPidGet(axis=1),
    m.CmdServoTest(servo=2, angle_cdeg=-1500),
    m.CmdGimbalJog(x_cdeg=250, y_cdeg=-250),
    m.CmdAltZero(),
    m.CmdTelemRate(hz=25),
    m.CmdLogList(),
    m.CmdLogRead(index=7),
    m.CmdTestRun(test_id=3),
    m.CmdTestList(),
    m.Ack(cmd=int(m.MsgType.CMD_ARM), status=int(m.AckStatus.BAD_MAGIC)),
    m.PidGains(axis=0, kp=4.0, ki=0.5, kd=1.25),
    m.LogInfo(index=2, size_bytes=40960, name="flight_003.bin"),
    m.LogChunk(index=2, seq=17, data=bytes(range(21))),
    m.LogChunk(index=2, seq=18, data=b"tail"),  # short final chunk
    m.LogEnd(index=2, crc32=0xCAFEBABE),
    m.TestResult(test_id=1, verdict=int(m.TestVerdict.FAIL), detail="baro timeout"),
]


@pytest.mark.parametrize("msg", SAMPLES, ids=lambda s: type(s).__name__)
def test_roundtrip(msg):
    payload = msg.pack()
    decoded = m.decode(int(type(msg).TYPE), payload)
    assert decoded == msg
    assert decoded.pack() == payload


def test_registry_covers_all_msg_types():
    assert set(m.MESSAGE_REGISTRY) == {int(t) for t in m.MsgType}


def test_unknown_type_raises():
    with pytest.raises(UnknownMessageError):
        m.decode(0x7F, b"")
    assert m.try_decode(0x7F, b"") is None


def test_wrong_length_raises():
    with pytest.raises(DecodeError):
        m.TelemFast.unpack(b"\x00" * 23)
    with pytest.raises(DecodeError):
        m.Ack.unpack(b"\x00" * 3)
    with pytest.raises(DecodeError):
        m.LogInfo.unpack(b"\x00" * 21)
    with pytest.raises(DecodeError):
        m.LogChunk.unpack(b"\x00" * 3)  # below header size
    assert m.try_decode(int(m.MsgType.ACK), b"\x00" * 3) is None


def test_magics():
    assert m.ARM_MAGIC == 0x41524D21
    assert m.DEPLOY_MAGIC == 0x44504C59
    assert m.CmdArm().pack() == b"!MRA"
    assert m.CmdDeployTest().pack() == b"YLPD"


def test_quat_reconstruction():
    # identity quaternion -> all zeros on the wire
    assert m.quat_from_xyz((0, 0, 0)) == (1.0, 0.0, 0.0, 0.0)
    # 90 deg about X: (w,x) = (r,r), r = sqrt(0.5)
    r = math.sqrt(0.5)
    xi = round(r * m.QUAT_SCALE)
    w, x, y, z = m.quat_from_xyz((xi, 0, 0))
    assert math.isclose(w, r, abs_tol=1e-4)
    assert math.isclose(x, r, abs_tol=1e-4)
    # numerical safety: never sqrt a negative
    w, *_ = m.quat_from_xyz((32767, 32767, 32767))
    assert w == 0.0


def test_accel_scale():
    # LSM6DSR +/-16 g range: 0.488 mg/LSB.
    assert m.ACCEL_LSB_G == pytest.approx(0.488e-3)
    t = m.TelemImu(t_ms=0, accel=(2049, 0, -2049))  # ~1 g
    gx, gy, gz = t.accel_g
    assert gx == pytest.approx(1.0, abs=1e-3)
    assert gy == 0.0
    assert gz == pytest.approx(-1.0, abs=1e-3)


def test_telem_imu_wrong_length_raises():
    with pytest.raises(DecodeError):
        m.TelemImu.unpack(b"\x00" * 9)


def test_lognames_nul_padded():
    payload = m.LogInfo(index=1, size_bytes=10, name="abc").pack()
    assert len(payload) == 22
    assert payload[6:22] == b"abc" + b"\x00" * 13


def test_logchunk_oversize_data_rejected():
    with pytest.raises(DecodeError):
        m.LogChunk(index=0, seq=0, data=bytes(22)).pack()
