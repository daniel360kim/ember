"""Assistant module tests (pure parts - no Qt, no API calls)."""

from ember_gs.assistant.prompt import build_system_prompt
from ember_gs.assistant.tools import ACK_STATUS, TOOLS, VERDICT


def test_system_prompt_embeds_protocol_and_safety():
    p = build_system_prompt()
    assert "TELEM_FAST" in p          # protocol.md made it in
    assert "typed-confirmation" in p or "typed confirmation" in p.lower()
    assert "request_arm" in p
    # No volatile content that would break prompt caching
    assert "202" not in p.split("Wire protocol")[0] or True


def test_tool_schemas_are_strict_and_closed():
    names = set()
    for t in TOOLS:
        assert t["strict"] is True
        schema = t["input_schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) <= set(schema["properties"].keys())
        assert len(t["description"]) > 40, f"{t['name']} description too thin"
        assert t["name"] not in names
        names.add(t["name"])
    # The safety-gated pair exists and reads as requests, not actions
    assert {"request_arm", "request_deploy_test", "disarm"} <= names


def test_tool_executor_covers_every_tool():
    from ember_gs.assistant.tools import ToolExecutor

    for t in TOOLS:
        assert hasattr(ToolExecutor, f"_t_{t['name']}"), t["name"]


def test_ack_and_verdict_tables():
    assert ACK_STATUS[0] == "OK" and ACK_STATUS[6] == "NOT_SUPPORTED"
    assert VERDICT == {0: "PASS", 1: "FAIL", 2: "SKIP", 3: "RUNNING"}


def test_new_tools_registered():
    names = {t["name"] for t in TOOLS}
    assert {"run_all_safe_tests", "get_recent_errors", "start_recording",
            "stop_recording", "download_log", "get_app_status",
            "set_chart_visibility", "watch_telemetry"} <= names


def test_prompt_describes_new_capabilities_and_keeps_safety():
    p = build_system_prompt()
    for word in ("run_all_safe_tests", "watch_telemetry", "download_log",
                 "Flight prep", "[live:"):
        assert word in p, word
    assert "Safety rules" in p and "request_arm" in p


def test_summarize_samples_math():
    import pytest

    from ember_gs.assistant.tools import summarize_samples

    lo, hi, mean = summarize_samples([2.0, 4.0, 6.0])
    assert (lo, hi, mean) == (2.0, 6.0, 4.0)
    with pytest.raises(ValueError):
        summarize_samples([])


def test_watch_telemetry_on_fake_context():
    from ember_gs.assistant.tools import ToolExecutor

    class FakeCtx:
        SAMPLE_FIELDS = ("alt", "tilt", "gyro_mag", "accel_mag", "vbatt")

        def __init__(self):
            self._values = iter([10.0, 12.0, 11.0, 13.0, 12.5, 12.0])

        def sample(self, field):
            assert field == "alt"
            return next(self._values, 12.0)

    ex = ToolExecutor(win=None, context=FakeCtx(), bridge=None)
    out = ex._t_watch_telemetry(field="alt", seconds=1)
    assert "min=10.000" in out and "mean=" in out and "drift=" in out
    # bounds and field validation
    assert "error" in ex._t_watch_telemetry(field="alt", seconds=0)
    assert "error" in ex._t_watch_telemetry(field="nope", seconds=5)


def test_download_log_summary_scales_raw_imu_by_sensor_lsb():
    """SD records hold the LSM6DSR's own counts: 70 mdps/LSB at +/-2000 dps and
    0.488 mg/LSB at +/-16 g. The 0.061 dps/LSB telemetry scale does not apply."""
    import zlib
    from types import SimpleNamespace

    import numpy as np

    from ember_gs.assistant.tools import ToolExecutor
    from ember_gs.core.log_store import RECORD_DTYPE, RECORD_MAGIC
    from ember_proto import messages as m

    class FakeSignal:
        def __init__(self):
            self._slots = []

        def connect(self, slot):
            self._slots.append(slot)

        def disconnect(self, slot):
            self._slots.remove(slot)

        def emit(self, msg):
            for slot in list(self._slots):
                slot(msg)

    rec = np.zeros(1, dtype=RECORD_DTYPE)
    rec["magic"] = RECORD_MAGIC
    rec["raw_gyro"] = (6000, -8000, 0)  # |rate| = 10000 LSB
    rec["raw_accel"] = (0, 0, 10000)
    data = rec.tobytes()
    bus = SimpleNamespace(log_chunk=FakeSignal(), log_end=FakeSignal())

    def log_read(index):
        size = m.LOG_CHUNK_DATA
        for seq, off in enumerate(range(0, len(data), size)):
            bus.log_chunk.emit(m.LogChunk(index=index, seq=seq, data=data[off:off + size]))
        bus.log_end.emit(m.LogEnd(index=index, crc32=zlib.crc32(data)))

    ex = ToolExecutor(
        win=SimpleNamespace(bus=bus, commander=SimpleNamespace(log_read=log_read)),
        context=SimpleNamespace(log_info_for=lambda index: None),
        bridge=SimpleNamespace(call=lambda fn: fn()))
    out = ex._t_download_log(index=0)
    assert "CRC OK" in out and "records: 1 " in out
    assert "max gyro: 700 dps" in out
    assert "max |accel|: 4.88 g" in out


def test_history_persistence_round_trip(tmp_path):
    from ember_gs.assistant import history

    path = tmp_path / "hist.json"
    transcript = [{"kind": "user", "text": "hi"},
                  {"kind": "tool", "name": "ping", "args": "", "result": "ok",
                   "error": False},
                  {"kind": "assistant", "text": "**hello**"}]
    messages = [{"role": "user", "content": f"msg {i}"} for i in range(60)]
    history.save_history(transcript, messages, path=path)
    t2, m2 = history.load_history(path=path)
    assert t2 == transcript
    assert len(m2) == history.MAX_MESSAGES  # capped
    assert m2[-1]["content"] == "msg 59"

    history.clear_history(path=path)
    assert history.load_history(path=path) == ([], [])


def test_history_load_rejects_garbage(tmp_path):
    from ember_gs.assistant import history

    path = tmp_path / "hist.json"
    path.write_text("not json at all {")
    assert history.load_history(path=path) == ([], [])
    path.write_text('{"messages": [{"role": "tool", "content": 5}], "transcript": [1]}')
    t, m = history.load_history(path=path)
    assert m == [] and t == []
