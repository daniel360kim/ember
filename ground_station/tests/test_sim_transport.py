"""SimTransport behaves like the flight computer over the wire. No Qt."""

import time

import pytest

from ember_proto import messages as m
from ember_proto.framing import FrameParser, encode_frame
from ember_gs.core.sim_transport import SimTransport


@pytest.fixture
def sim():
    t = SimTransport()
    yield t
    t.close()


def drain(sim, duration=0.5, want=None, parser=None):
    """Collect decoded messages for `duration` s (or until want(msgs) is true)."""
    parser = parser or FrameParser()
    msgs = []
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        data = sim.read()
        for frame in parser.feed(data):
            msg = m.try_decode(frame.type, frame.payload)
            if msg is not None:
                msgs.append(msg)
        if want is not None and want(msgs):
            break
    return msgs


def send(sim, msg):
    sim.write(encode_frame(int(type(msg).TYPE), msg.pack()))


def acks_for(msgs, cmd_type):
    return [x for x in msgs if isinstance(x, m.Ack) and x.cmd == int(cmd_type)]


def test_telemetry_flows_and_parses(sim):
    msgs = drain(sim, duration=1.5)
    fast = [x for x in msgs if isinstance(x, m.TelemFast)]
    status = [x for x in msgs if isinstance(x, m.TelemStatus)]
    assert len(fast) >= 5
    assert len(status) >= 1
    assert all(f.state == int(m.FlightState.IDLE) for f in fast)


def test_telem_imu_emitted_with_fast(sim):
    msgs = drain(sim, duration=1.5)
    fast = [x for x in msgs if isinstance(x, m.TelemFast)]
    imu = [x for x in msgs if isinstance(x, m.TelemImu)]
    # Same cadence as TELEM_FAST (allow one packet of slack at the edges).
    assert abs(len(imu) - len(fast)) <= 1
    # On the pad: ~1 g on body Z, near-zero X/Y.
    gz = [t.accel_g[2] for t in imu]
    assert all(0.9 < g < 1.1 for g in gz)
    assert all(abs(t.accel_g[0]) < 0.2 and abs(t.accel_g[1]) < 0.2 for t in imu)


def test_telem_rate_command(sim):
    send(sim, m.CmdTelemRate(hz=40))
    drain(sim, duration=0.3)  # let the ack and rate change settle
    msgs = drain(sim, duration=1.0)
    fast = [x for x in msgs if isinstance(x, m.TelemFast)]
    # commanded 40 Hz over 1 s; allow generous scheduling slack
    assert 25 <= len(fast) <= 55


def test_ping_ack_ok(sim):
    send(sim, m.CmdPing())
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_PING))
    (ack,) = acks_for(msgs, m.MsgType.CMD_PING)
    assert ack.status == int(m.AckStatus.OK)


def test_wrong_arm_magic_bad_magic(sim):
    send(sim, m.CmdArm(magic=0x12345678))
    msgs = drain(sim, duration=1.0, want=lambda ms: acks_for(ms, m.MsgType.CMD_ARM))
    (ack,) = acks_for(msgs, m.MsgType.CMD_ARM)
    assert ack.status == int(m.AckStatus.BAD_MAGIC)
    assert sim.model.state == m.FlightState.IDLE


def test_arm_then_deploy_test_wrong_state(sim):
    send(sim, m.CmdArm(magic=m.ARM_MAGIC))
    msgs = drain(sim, duration=1.0, want=lambda ms: acks_for(ms, m.MsgType.CMD_ARM))
    assert acks_for(msgs, m.MsgType.CMD_ARM)[0].status == int(m.AckStatus.OK)

    send(sim, m.CmdDeployTest(magic=m.DEPLOY_MAGIC))
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_DEPLOY_TEST))
    (ack,) = acks_for(msgs, m.MsgType.CMD_DEPLOY_TEST)
    assert ack.status == int(m.AckStatus.WRONG_STATE)


def test_servo_test_semantics(sim):
    # deploy servo: raw degrees 0-180 -> out-of-range angle is BAD_PARAM
    send(sim, m.CmdServoTest(servo=0, angle_cdeg=-100))
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_SERVO_TEST))
    assert acks_for(msgs, m.MsgType.CMD_SERVO_TEST)[0].status == int(m.AckStatus.BAD_PARAM)

    # gimbal: clamped, always OK while IDLE
    send(sim, m.CmdServoTest(servo=1, angle_cdeg=2000))
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_SERVO_TEST))
    assert acks_for(msgs, m.MsgType.CMD_SERVO_TEST)[0].status == int(m.AckStatus.OK)
    assert sim.model.gimbal_cmd_x == 5.0  # clamped to +5 deg

    # while armed: WRONG_STATE
    send(sim, m.CmdArm(magic=m.ARM_MAGIC))
    drain(sim, duration=1.0, want=lambda ms: acks_for(ms, m.MsgType.CMD_ARM))
    send(sim, m.CmdServoTest(servo=0, angle_cdeg=9000))
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_SERVO_TEST))
    assert acks_for(msgs, m.MsgType.CMD_SERVO_TEST)[0].status == int(m.AckStatus.WRONG_STATE)


def test_pid_set_get_roundtrip(sim):
    send(sim, m.CmdPidSet(axis=1, kp=9.0, ki=0.25, kd=2.0))
    drain(sim, duration=0.5, want=lambda ms: acks_for(ms, m.MsgType.CMD_PID_SET))
    send(sim, m.CmdPidGet(axis=1))
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: any(isinstance(x, m.PidGains) for x in ms))
    gains = next(x for x in msgs if isinstance(x, m.PidGains))
    assert (gains.axis, gains.kp, gains.ki, gains.kd) == (1, 9.0, 0.25, 2.0)


def test_test_list_then_run(sim):
    # TEST_LIST: one TestResult per test (verdict skip, detail = name), then Ack.
    send(sim, m.CmdTestList())
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_TEST_LIST))
    listing = [x for x in msgs if isinstance(x, m.TestResult)]
    assert [(r.test_id, r.detail) for r in listing] == [
        (0, "baro read"), (1, "imu read"), (2, "sd card"),
        (3, "radio init"), (4, "rails"), (5, "baro interrupt"),
        (6, "imu interrupt"), (7, "sd bench"), (8, "gimbal sweep"),
        (9, "buzzer"), (10, "led cycle")]
    assert all(r.verdict == int(m.TestVerdict.SKIP) for r in listing)

    # Instant TEST_RUN: exactly one TEST_RESULT (pass/fail) then the Ack.
    send(sim, m.CmdTestRun(test_id=3))
    msgs = drain(sim, duration=2.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_TEST_RUN))
    results = [x for x in msgs if isinstance(x, m.TestResult)]
    assert len(results) == 1
    assert results[0].test_id == 3
    assert results[0].verdict == int(m.TestVerdict.FAIL)


def test_phased_test_running_then_final(sim):
    # Phased test (id 5, baro interrupt): RUNNING first, PASS after ~0.7 s.
    send(sim, m.CmdTestRun(test_id=5))
    msgs = drain(sim, duration=3.0,
                 want=lambda ms: any(
                     isinstance(x, m.TestResult)
                     and x.verdict != int(m.TestVerdict.RUNNING) for x in ms))
    results = [x for x in msgs if isinstance(x, m.TestResult)]
    assert [r.verdict for r in results] == [
        int(m.TestVerdict.RUNNING), int(m.TestVerdict.PASS)]
    assert all(r.test_id == 5 for r in results)
    (ack,) = acks_for(msgs, m.MsgType.CMD_TEST_RUN)
    assert ack.status == int(m.AckStatus.OK)


def test_second_test_while_running_is_busy(sim):
    send(sim, m.CmdTestRun(test_id=8))  # gimbal sweep, ~4 s
    drain(sim, duration=1.0, want=lambda ms: acks_for(ms, m.MsgType.CMD_TEST_RUN))
    send(sim, m.CmdTestRun(test_id=0))
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_TEST_RUN))
    (ack,) = acks_for(msgs, m.MsgType.CMD_TEST_RUN)
    assert ack.status == int(m.AckStatus.BUSY)


def test_actuator_test_wrong_state_when_armed(sim):
    send(sim, m.CmdArm(magic=m.ARM_MAGIC))
    drain(sim, duration=1.0, want=lambda ms: acks_for(ms, m.MsgType.CMD_ARM))
    for tid in (8, 9, 10):
        send(sim, m.CmdTestRun(test_id=tid))
        msgs = drain(sim, duration=1.0,
                     want=lambda ms: acks_for(ms, m.MsgType.CMD_TEST_RUN))
        (ack,) = acks_for(msgs, m.MsgType.CMD_TEST_RUN)
        assert ack.status == int(m.AckStatus.WRONG_STATE)
    # Non-actuator tests still run while armed.
    send(sim, m.CmdTestRun(test_id=0))
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: acks_for(ms, m.MsgType.CMD_TEST_RUN))
    (ack,) = acks_for(msgs, m.MsgType.CMD_TEST_RUN)
    assert ack.status == int(m.AckStatus.OK)


def test_log_download_chunks_and_crc(sim):
    import zlib

    send(sim, m.CmdLogList())
    msgs = drain(sim, duration=1.0,
                 want=lambda ms: len([x for x in ms if isinstance(x, m.LogInfo)]) >= 3)
    infos = [x for x in msgs if isinstance(x, m.LogInfo)]
    assert [i.name for i in infos] == ["flight001.bin", "flight002.bin", "flight003.bin"]

    target = infos[0]
    send(sim, m.CmdLogRead(index=target.index))
    msgs = drain(sim, duration=5.0,
                 want=lambda ms: any(isinstance(x, m.LogEnd) for x in ms))
    chunks = sorted((x for x in msgs if isinstance(x, m.LogChunk)), key=lambda c: c.seq)
    end = next(x for x in msgs if isinstance(x, m.LogEnd))
    data = b"".join(c.data for c in chunks)
    assert len(data) == target.size_bytes
    assert zlib.crc32(data) & 0xFFFFFFFF == end.crc32
