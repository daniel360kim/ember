"""The conversation with the assistant. It goes on while no page is open, and is kept on this computer."""

from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Callable

from ..core.files import read_json, write_json
from .prompt import PROMPT
from .providers import Config, Provider, ProviderError, Stopped, create_provider, read_config
from .tools import TOOLS, Toolbox, ToolFailed

if TYPE_CHECKING:
    from ..core.station import Station

ANSWER_WITHIN = 180.0       # s for the operator to answer a question
_ROUNDS = 30                # answers of the model to one message
_KEPT = 200                 # items in the file
_REMEMBERED = 40            # messages of an earlier session that the model gets


class _Run:
    """One message of the operator and all that the model does about it. Once it is over, whatever its thread still does counts for nothing:
    a service that says nothing cannot be interrupted, and nobody should have to wait for it."""

    def __init__(self, provider: Provider, messages: list[dict]) -> None:
        self.provider, self.messages = provider, messages
        self.over = threading.Event()
        self.answered = threading.Event()
        self.answer: tuple[bool, str | None] = (False, None)


class Assistant:
    def __init__(self, station: Station, create: Callable[[Config], Provider] = create_provider) -> None:
        self.station = station
        self._create = create
        self._file = station.folder / "assistant.json"
        self._lock = threading.RLock()
        self._events: deque[tuple[int, dict]] = deque(maxlen=2000)
        self._count = 0
        self._ids = itertools.count(1)
        self._provider: Provider | None = None
        self._run: _Run | None = None
        self.question: dict | None = None
        self.items: list[dict] = [item for item in read_json(self._file, {}).get("items", []) if isinstance(item, dict) and "kind" in item]
        self._messages = self._remembered()

    # --- for the pages ------------------------------------------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self._run is not None

    def status(self) -> dict:
        try:
            config = read_config()
            self._provider = self._provider or self._create(config)
        except ProviderError as e:
            return {"ready": False, "label": "", "problem": str(e)}
        return {"ready": True, "label": config.model, "problem": None}

    def view(self) -> dict:
        with self._lock:
            return {"items": [dict(item) for item in self.items], "busy": self.busy, "question": self.question}

    def since(self, place: int) -> tuple[int, list[dict]]:
        """What has happened after ``place``, for the live feed; everything when it is too long ago."""
        with self._lock:
            if place == self._count:
                return place, []
            if place < 0 or not self._events or self._events[0][0] > place + 1:
                return self._count, [{"type": "view", "view": self.view()}]
            out: list[dict] = []
            for n, event in self._events:
                if n <= place:
                    continue
                if event["type"] == "view":
                    out = [{"type": "view", "view": self.view()}]      # as it is now, with everything that came later
                    break
                if out and out[-1]["type"] == "delta" and out[-1]["kind"] == event["kind"]:
                    out[-1] = {**event, "text": out[-1]["text"] + event["text"]}
                else:
                    out.append(event)
            return self._count, out

    def say(self, text: str) -> str | None:
        """A message of the operator. Returns why it cannot be answered."""
        with self._lock:
            if self.busy:
                return "The assistant is still answering. Stop it first."
            if problem := self.status()["problem"]:
                return problem
            self.items.append({"kind": "user", "text": text})
            self._run = run = _Run(self._provider, [*self._messages, {"role": "user", "content": f"{text}\n\n[Now: {self._now()}]"}])
            threading.Thread(target=self._work, args=(run,), name="assistant", daemon=True).start()
            self._changed()
        return None

    def stop(self) -> None:
        with self._lock:
            if self._run is not None:
                self._end(self._run, ("note", "Stopped"))

    def reset(self) -> None:
        with self._lock:
            if self._run is not None:
                self._end(self._run)
            self.items, self._messages = [], []
            self._keep()
            self._changed()

    def answer(self, id: str, ok: bool, word: str | None = None) -> bool:
        """The operator's answer to a question. False when it is no longer open, or the word is wrong."""
        with self._lock:
            if self._run is None or self.question is None or self.question["id"] != id or (ok and self.question["word"] not in (None, word)):
                return False
            self.question = None
            self._run.answer = (ok, word)
            self._run.answered.set()
            self._changed()
        return True

    # --- the conversation ------------------------------------------------------------------------------------------------------

    def _work(self, run: _Run) -> None:
        said = None
        try:
            self._converse(run)
        except Stopped:
            return      # whoever stopped it has said so
        except ProviderError as e:
            said = ("error", str(e))
        except Exception as e:  # noqa: BLE001  whatever it is, the operator sees it and the station goes on
            said = ("error", f"The assistant failed: {type(e).__name__}: {e}")
        with self._lock:
            if self._run is run:
                self._end(run, said, finished=said is None)

    def _end(self, run: _Run, said: tuple[str, str] | None = None, *, finished: bool = False) -> None:
        """With the lock."""
        run.over.set()
        run.answered.set()
        self._run = self.question = None
        if finished:
            self._messages = run.messages
        else:       # an exchange that broke off would spoil the next request; what was asked stays, as text
            asked = next((item["text"] for item in reversed(self.items) if item["kind"] == "user"), "")
            self._messages = [*self._messages, {"role": "user", "content": asked}, {"role": "assistant", "content": "(This was interrupted.)"}]
            for item in self.items:
                if item["kind"] == "tool" and item["output"] is None:
                    item["output"], item["failed"] = "Stopped", True
        if said is not None:
            self.items.append({"kind": said[0], "text": said[1]})
        self._keep()
        self._changed()

    def _converse(self, run: _Run) -> None:
        tools = Toolbox(self.station, lambda *question: self._ask(run, *question), run.over.is_set)
        for _ in range(_ROUNDS):
            turn = run.provider.turn(PROMPT, run.messages, TOOLS, lambda kind, text: self._delta(run, kind, text), run.over.is_set)
            if run.over.is_set():
                raise Stopped
            if turn.refused:
                raise ProviderError("The model declined to answer this.")
            run.messages.append(turn.message)
            if turn.cut_off:
                self._note(run, "The answer was too long and ends here.")
            if not turn.calls:
                return
            run.messages += run.provider.results([(call, *self._use(run, tools, call.name, call.input)) for call in turn.calls])
        self._note(run, f"Stopped after {_ROUNDS} steps. Say “go on” to let it continue.")

    def _use(self, run: _Run, tools: Toolbox, name: str, args: dict | None) -> tuple[str, bool]:
        item = {"kind": "tool", "name": name, "input": ", ".join(f"{key} {value}" for key, value in (args or {}).items()), "output": None, "failed": False}
        with self._lock:
            if run.over.is_set():
                raise Stopped
            self.items.append(item)
            self._changed()
        try:
            out, failed = tools.run(name, args), False
        except ToolFailed as e:
            out, failed = str(e), True
        except (TypeError, ValueError, KeyError) as e:
            out, failed = f"The input does not fit: {e}", True
        with self._lock:
            if run.over.is_set():
                raise Stopped
            item["output"], item["failed"] = out, failed
            self._changed()
        return out, failed

    def _ask(self, run: _Run, title: str, detail: str, word: str | None, refusal: Callable[[], str | None]) -> str | None:
        """Put a question to the operator. Returns why it was not allowed."""
        with self._lock:
            if run.over.is_set():
                raise Stopped
            run.answered.clear()
            self.question = {"id": str(next(self._ids)), "title": title, "detail": detail, "word": word}
            self._changed()
        why = "The operator did not answer within three minutes."
        deadline = time.monotonic() + ANSWER_WITHIN
        while time.monotonic() < deadline and not run.answered.wait(0.25):
            if gone := refusal():       # the cable was pulled, or somebody armed the board meanwhile
                why = f"The question was withdrawn: {gone}"
                break
        with self._lock:
            if run.over.is_set():
                raise Stopped
            if not run.answered.is_set():
                self.question = None
                self._changed()
                return why
            ok, given = run.answer
            return None if ok and word in (None, given) else "The operator did not allow it."

    def _now(self) -> str:
        """So that simple questions need no tool."""
        view = self.station.view()
        link, board = view["link"], view["board"]
        if link["status"] != "live":
            return f"link {link['status']}, no fresh data"
        source = {"serial": "real board", "sim": "simulated board", "replay": "replay of a recording"}[link["source"]]
        alerts = "; ".join(alert["title"] for alert in view["alerts"])
        return f"{source}, {board['phase']}, altitude {board['altitude']} m, tilt {board['tilt']}°, {f'alerts: {alerts}' if alerts else 'no alerts'}"

    # --- record ------------------------------------------------------------------------------------------------------------------

    def _delta(self, run: _Run, kind: str, text: str) -> None:
        with self._lock:
            if run.over.is_set():
                raise Stopped
            if self.items and self.items[-1]["kind"] == kind:
                self.items[-1]["text"] += text
            else:
                self.items.append({"kind": kind, "text": text})
            self._say({"type": "delta", "kind": kind, "text": text})

    def _note(self, run: _Run, text: str) -> None:
        with self._lock:
            if not run.over.is_set():
                self.items.append({"kind": "note", "text": text})
                self._changed()

    def _changed(self) -> None:
        self._say({"type": "view"})

    def _say(self, event: dict) -> None:
        self._count += 1
        self._events.append((self._count, event))

    def _remembered(self) -> list[dict]:
        """Of an earlier session, only what was said."""
        said = [{"role": item["kind"], "content": item["text"]} for item in self.items if item["kind"] in ("user", "assistant") and item.get("text")][-_REMEMBERED:]
        while said and said[0]["role"] != "user":
            said.pop(0)
        return said

    def _keep(self) -> None:
        try:
            write_json(self._file, {"items": self.items[-_KEPT:]})
        except OSError:
            pass    # it is only a convenience
