"""One field of work of the station: servos, gains, self tests, SD card."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable

from ember_proto import messages as m

from .commander import Refused, reason

if TYPE_CHECKING:
    from .station import Station


class Part:
    def __init__(self, station: Station) -> None:
        self.station = station

    @property
    def commands(self) -> dict[str, Callable[..., str]]:
        """By name. They run on a thread of whoever asked, return what to say when it worked and raise Refused when it did not."""
        return {}

    def forget(self) -> None:
        """The board has started again, or it is another one: nothing that was known about it holds."""

    def meet(self) -> None:
        """Ask a board that has just been met what one wants to know. Runs on a thread of its own."""

    def heard(self, message: object) -> None:
        """Every message, with the station locked."""

    def tick(self, now: float) -> None:
        """Ten times a second, with the station locked."""

    def view(self) -> Any:
        raise NotImplementedError

    def do(self, message: object, **waiting: Any) -> None:
        """Have the board do something, or raise why it did not."""
        status = self.station.commander.ask(message, **waiting)
        if status is not m.AckStatus.OK:
            raise Refused(reason(status, phase=self.station.board.phase))


def number(value: Any, name: str, low: float, high: float) -> float:
    """An argument of a command."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise Refused(f"{name[0].upper()}{name[1:]} has to be a number.")
    if not low <= value <= high:
        raise Refused(f"{name[0].upper()}{name[1:]} has to be between {low:g} and {high:g}.")
    return float(value)


def confirmed(given: Any, word: str) -> None:
    """The word that the operator has to type is checked here, so that nothing can go around the dialog."""
    if given != word:
        raise Refused(f"Type {word} to confirm.")
