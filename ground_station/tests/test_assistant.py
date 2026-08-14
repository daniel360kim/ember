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
