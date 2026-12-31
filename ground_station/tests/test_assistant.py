"""The assistant with a model that says what the test wants: what it may do, what it has to ask, and how it stops."""

from __future__ import annotations

import http.server
import json
import threading
import time

import pytest

from ember_gs.assistant import chat, providers
from ember_gs.assistant.chat import Assistant
from ember_gs.assistant.providers import Call, Config, OpenAIProvider, Provider, ProviderError, Turn, create_provider, read_config
from ember_gs.assistant.tools import TOOLS

from .conftest import connect, wait


class Scripted(Provider):
    """Each step is a text, a list of calls, an exception, or a function to run instead."""

    def __init__(self, *steps) -> None:
        super().__init__(Config("test", "test-model"))
        self.steps, self.heard = list(steps), []

    def turn(self, system, messages, tools, say, stopped):
        self.heard.append(list(messages))
        step = self.steps.pop(0)
        if callable(step):
            step = step(stopped)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            for word in step.split(" "):
                say("assistant", word + " ")
            return Turn({"role": "assistant", "content": step})
        return Turn({"role": "assistant", "content": step}, [Call(str(k), name, args) for k, (name, args) in enumerate(step)])

    def results(self, results):
        return [{"role": "user", "content": [(call.name, text, failed) for call, text, failed in results]}]


@pytest.fixture
def talk(station, monkeypatch):
    monkeypatch.setenv("ASSISTANT_PROVIDER", "anthropic")

    def talk(*steps) -> tuple[Assistant, Scripted]:
        model = Scripted(*steps)
        return Assistant(station, lambda config: model), model

    return talk


def until(what, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while not (value := what()):
        assert time.monotonic() < deadline, "waited in vain"
        time.sleep(0.01)
    return value


def say(assistant: Assistant, text: str) -> dict:
    assert assistant.say(text) is None
    until(lambda: not assistant.busy)
    return assistant.items[-1]


def test_an_answer_and_what_is_remembered(station, talk):
    assistant, model = talk("Hello there", "Again")
    assert say(assistant, "Hi") == {"kind": "assistant", "text": "Hello there "}
    say(assistant, "And?")
    assert model.heard[0][0]["content"].startswith("Hi\n\n[Now: link closed")
    assert [message["role"] for message in model.heard[1]] == ["user", "assistant", "user"]
    again, model = talk("Yes")      # after a restart of the ground station
    assert [item["text"] for item in again.items] == ["Hi", "Hello there ", "And?", "Again "]
    say(again, "Still there?")
    assert [message["role"] for message in model.heard[0]] == ["user", "assistant", "user", "assistant", "user"]


def test_tools_see_and_move_the_real_thing(station, talk):
    connect(station)
    assistant, model = talk([("look", {"part": "board"}), ("move_nozzle", {"x": 2, "y": 1}), ("move_nozzle", {"x": 40, "y": 1}), ("look", {}), ("fly", {})], "Done")
    say(assistant, "Move it")
    results = model.heard[1][-1]["content"]
    assert [failed for *_, failed in results] == [False, False, True, True, True]
    assert '"phase":"IDLE"' in results[0][1] and results[2][1] == "X has to be between -5 and 5."
    wait(station, lambda: station.board.gimbal == (2, 1))
    tools = [item for item in assistant.items if item["kind"] == "tool"]
    assert tools[1] == {"kind": "tool", "name": "move_nozzle", "input": "x 2, y 1", "output": "Nozzle at 2°, 1°", "failed": False}


def test_arming_is_only_the_operators(station, talk):
    connect(station)
    assistant, model = talk([("propose_arming", {})], [("propose_arming", {})], "Armed")
    assistant.say("Arm it")
    question = until(lambda: assistant.question)
    assert question["word"] == "ARM" and "steers, and releases the parachute" in question["detail"] and "Not calibrated" in question["detail"]
    assert not assistant.answer(question["id"], True) and not assistant.answer(question["id"], True, "arm") and not assistant.answer("999", True, "ARM")
    assert station.board.phase == "IDLE"
    assert assistant.answer(question["id"], False)
    second = until(lambda: assistant.question if assistant.question and assistant.question["id"] != question["id"] else None)
    assert model.heard[1][-1]["content"] == [("propose_arming", "The operator did not allow it.", True)]
    assert not assistant.answer(question["id"], True, "ARM")
    assert assistant.answer(second["id"], True, "ARM")
    until(lambda: not assistant.busy)
    assert station.board.phase == "ARMED"


def test_the_model_cannot_give_the_word_itself(station, talk):
    connect(station)
    assistant, model = talk([("propose_arming", {"confirm": "ARM"}), ("arm", {"confirm": "ARM"}), ("hold_servo", {"servo": "chute", "angle": 150})], "No")
    say(assistant, "Arm it")
    assert all(failed for *_, failed in model.heard[1][-1]["content"]) and station.board.phase == "IDLE"
    assert not any("ARM" in json.dumps(tool).replace("ARMED", "") for tool in TOOLS)


def test_a_question_goes_when_the_board_goes(station, talk, monkeypatch):
    monkeypatch.setattr("ember_gs.core.station.AWAY", 30.0)
    connect(station)
    assistant, model = talk([("write_gains", {"axis": "x", "kp": 1, "ki": 0, "kd": 0})], "Oh")
    assistant.say("More kp")
    until(lambda: assistant.question)
    station.simulate({"unplug": True})
    until(lambda: not assistant.busy)
    (_, text, failed), = model.heard[1][-1]["content"]
    assert failed and text.startswith("The question was withdrawn: The connection is lost.")


def test_an_unanswered_question_is_no_refusal(station, talk, monkeypatch):
    monkeypatch.setattr(chat, "ANSWER_WITHIN", 0.3)
    connect(station)
    assistant, model = talk([("propose_parachute_test", {})], "Fine")
    say(assistant, "Test the parachute")
    assert "did not answer" in model.heard[1][-1]["content"][0][1] and assistant.question is None


def test_stop_does_not_wait_for_a_silent_service(station, talk):
    silent, seen = threading.Event(), []

    def hang(stopped):
        silent.wait(10)
        seen.append(stopped())
        return "Too late"

    assistant, model = talk(hang, "Here again")
    assistant.say("Hello?")
    until(lambda: model.heard)
    before = time.monotonic()
    assistant.stop()
    assert time.monotonic() - before < 0.5 and not assistant.busy and assistant.items[-1] == {"kind": "note", "text": "Stopped"}
    assert say(assistant, "And now?") == {"kind": "assistant", "text": "Here again "}
    silent.set()
    until(lambda: seen)
    time.sleep(0.05)
    assert seen == [True] and assistant.items[-1]["text"] == "Here again "       # what comes late counts for nothing
    assert model.heard[1][-2] == {"role": "assistant", "content": "(This was interrupted.)"}


def test_reset_while_it_answers(station, talk):
    silent = threading.Event()
    assistant, model = talk(lambda stopped: silent.wait(10) and "Late" or "Late")
    assistant.say("Hello?")
    until(lambda: model.heard)
    assistant.reset()
    silent.set()
    time.sleep(0.05)
    assert assistant.view() == {"items": [], "busy": False, "question": None}


def test_stop_while_a_question_is_open(station, talk):
    connect(station)
    assistant, _ = talk([("propose_arming", {})])
    assistant.say("Arm it")
    question = until(lambda: assistant.question)
    assistant.stop()
    assert assistant.question is None and not assistant.answer(question["id"], True, "ARM")
    time.sleep(0.4)
    assert station.board.phase == "IDLE" and assistant.items[-2]["output"] == "Stopped"


def test_errors_are_words_and_do_not_spoil_what_follows(station, talk):
    assistant, model = talk(ProviderError("The credit is used up."), ZeroDivisionError("oops"), "Better")
    assert say(assistant, "One") == {"kind": "error", "text": "The credit is used up."}
    assert "ZeroDivisionError: oops" in say(assistant, "Two")["text"]
    assert say(assistant, "Three")["kind"] == "assistant"
    assert [message["role"] for message in model.heard[2]] == ["user", "assistant"] * 2 + ["user"]


def test_the_feed_gets_pieces_and_then_everything(station, talk):
    assistant, _ = talk("one two three")
    place, events = assistant.since(-1)
    assert events[0]["type"] == "view"
    say(assistant, "Count")
    _, events = assistant.since(place)
    assert events[-1]["view"]["items"][-1]["text"] == "one two three " and assistant.since(assistant._count)[1] == []


# --- the services ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("env, needle", [
    ({"ASSISTANT_PROVIDER": "bard"}, "anthropic or openai"), ({"ASSISTANT_PROVIDER": "openai"}, "ASSISTANT_MODEL"),
    ({"ASSISTANT_PROVIDER": "openai", "ASSISTANT_MODEL": "x"}, "ASSISTANT_API_KEY"),
])
def test_what_is_missing_is_named(env, needle):
    with pytest.raises(ProviderError, match=needle):
        read_config(env)


def test_defaults():
    assert read_config({}) == Config("anthropic", "claude-opus-5-6")
    assert read_config({"ANTHROPIC_API_KEY": " k ", "ASSISTANT_MODEL": "claude-haiku-5-5"}) == Config("anthropic", "claude-haiku-5-5", api_key="k")
    assert isinstance(create_provider(Config("anthropic", "claude-opus-5-6", api_key="k")), providers.AnthropicProvider)


class Endpoint:
    """Speaks just enough HTTP to answer a chat completion, whole or not."""

    def __init__(self, status: int, body: bytes, announced: int | None = None) -> None:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["content-length"]))
                self.send_response(status)
                self.send_header("content-type", "text/event-stream" if status == 200 else "application/json")
                self.send_header("content-length", str(len(body) if announced is None else announced))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoint(monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    made = []

    def endpoint(*args) -> str:
        made.append(Endpoint(*args))
        return made[-1].url

    yield endpoint
    for one in made:
        one.close()


def ask(provider: Provider) -> tuple[Turn, list]:
    said: list = []
    return provider.turn("system", [{"role": "user", "content": "Hi"}], TOOLS, lambda *piece: said.append(piece), lambda: False), said


def chunk(delta: dict, reason: str | None = None) -> bytes:
    return b"data: " + json.dumps({"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}).encode() + b"\n\n"


def test_openai_compatible_endpoint(endpoint):
    body = b"".join([
        chunk({"role": "assistant", "content": "Look"}), chunk({"content": "ing"}),
        chunk({"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": {"name": "look", "arguments": '{"part":'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "board"}'}}]}), chunk({}, "tool_calls"), b"data: [DONE]\n\n",
    ])
    provider = OpenAIProvider(Config("openai", "m", endpoint(200, body), "k"))
    turn, said = ask(provider)
    assert said == [("assistant", "Look"), ("assistant", "ing")]
    assert turn.calls == [Call("a", "look", {"part": "board"})] and turn.message["tool_calls"][0]["function"]["name"] == "look"
    assert provider.results([(turn.calls[0], "text", True)]) == [{"role": "tool", "tool_call_id": "a", "content": "Failed: text"}]


def test_an_answer_that_breaks_off(endpoint):
    provider = OpenAIProvider(Config("openai", "m", endpoint(200, chunk({"content": "Hel"}), 100_000), "k"))
    with pytest.raises(ProviderError, match="broke off"):
        ask(provider)


@pytest.mark.parametrize("make", [
    lambda url: OpenAIProvider(Config("openai", "m", url, "k")),
    lambda url: _anthropic(url),
])
def test_what_the_service_says_is_passed_on_once(endpoint, make):
    said = {"type": "error", "error": {"type": "invalid_request_error", "message": "The tool list is too long"}}
    with pytest.raises(ProviderError) as e:
        ask(make(endpoint(400, json.dumps(said).encode())))
    assert str(e.value).endswith("reports an error: The tool list is too long (HTTP 400).")


def test_anthropic_errors_in_the_stream(endpoint):
    event = b"event: error\ndata: " + json.dumps({"type": "error", "error": {"type": "api_error", "message": "Internal error"}}).encode() + b"\n\n"
    with pytest.raises(ProviderError, match="Internal error"):
        ask(_anthropic(endpoint(200, event)))


def _anthropic(url: str) -> Provider:
    provider = providers.AnthropicProvider(Config("anthropic", "claude-opus-5-6", api_key="k"))
    provider._client = provider._client.with_options(base_url=url, max_retries=0)
    return provider
