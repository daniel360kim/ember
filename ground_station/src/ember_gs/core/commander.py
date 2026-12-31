"""Sends commands and knows what became of them.

The board answers every command with an acknowledgement that names only its type, so answers are matched to
commands of the same type in the order they were sent. That includes the ones nobody waits for: otherwise the
answer to a jog from a moving mouse would be taken for the answer to the one that ends it.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable

from ember_proto import messages as m
from ember_proto.framing import encode_frame

FORGOTTEN = 15.0        # s after which nobody expects an answer any more


@dataclass
class Answer:
    status: m.AckStatus | None = None
    #: s from the last time it was sent to the answer
    after: float = 0.0


@dataclass
class _Sent:
    at: float
    answer: Answer = field(default_factory=Answer)


class Refused(Exception):
    """The board does not do it, or cannot be asked. The message is for the operator: what happened, and what to do."""


class Commander:
    def __init__(self, changed: threading.Condition, write: Callable[[bytes, object], None]) -> None:
        """``changed`` is notified after everything that arrives. ``write`` raises Refused when there is no connection."""
        self.changed = changed
        self.version = 1        # of the protocol: that of the board, which ignores any other
        self._write = write
        self._sent: dict[int, deque[_Sent]] = defaultdict(deque)

    def tell(self, msg, answer: Answer | None = None) -> None:
        """Send without waiting."""
        with self.changed:
            kind = int(type(msg).TYPE)
            now = time.monotonic()
            waiting = self._sent[kind]
            while waiting and now - waiting[0].at > FORGOTTEN:
                waiting.popleft()
            self._write(encode_frame(kind, msg.pack(), self.version), msg)
            waiting.append(_Sent(now, answer or Answer()))

    def ask(self, msg, *, timeout: float = 0.6, tries: int = 3, until: Callable[[], bool] | None = None) -> m.AckStatus | None:
        """Send and wait for the answer. None when there is none.

        Args:
            timeout: s for each try.
            tries: 1 for what must not happen twice when only the answer was lost.
            until: ends the waiting as well: what the command was for has happened.
        """
        answer = Answer()
        with self.changed:
            for _ in range(tries):
                self.tell(msg, answer)
                if self.changed.wait_for(lambda: answer.status is not None or (until is not None and until()), timeout):
                    break
        return answer.status

    def on_ack(self, ack: m.Ack) -> float | None:
        """Returns how long the answer took, s, if the command is known."""
        waiting = self._sent[ack.cmd]
        if not waiting:
            return None
        sent = waiting.popleft()
        try:
            sent.answer.status = m.AckStatus(ack.status)
        except ValueError:      # from a newer firmware
            sent.answer.status = m.AckStatus.NOT_SUPPORTED
        sent.answer.after = time.monotonic() - sent.at
        return sent.answer.after

    def forget(self) -> None:
        self._sent.clear()


def reason(status: m.AckStatus | None, *, phase: str | None = None) -> str:
    """Why a command was not carried out, in words for the operator."""
    match status:
        case None:
            return "The board did not answer. Check the cable; if it goes on, switch the board off and on."
        case m.AckStatus.WRONG_STATE:
            return f"The board refuses this{f' while it is in {phase}' if phase else ' in its present state'}."
        case m.AckStatus.BAD_PARAM:
            return "The board does not accept this value; it is outside what the firmware allows."
        case m.AckStatus.UNKNOWN_CMD:
            return "The firmware on this board does not know this command. Flash the newest firmware to use it."
        case m.AckStatus.BUSY:
            return "The board is busy with something else, such as a test or a download. Try again in a moment."
        case m.AckStatus.NOT_SUPPORTED:
            return "This works only over USB, not over the radio."
        case m.AckStatus.STORAGE_FAILED:
            return "The board could not write this to its memory. It applies until the board is switched off."
        case _:
            return f"The board answered {status.name}."
