"""Gains of the controller. The board forgets changes when it is switched off, so sets of them are kept on this computer."""

from __future__ import annotations

import math
from datetime import date

from ember_proto import messages as m

from .commander import Refused
from .files import read_json, write_json
from .part import Part, number

DEFAULTS = {"kp": 0.8, "ki": 0.1, "kd": 0.15}       # pid_controller.h
AXES = ("x", "y")


class Gains(Part):
    def __init__(self, station) -> None:
        super().__init__(station)
        self._file = station.folder / "gains.json"
        self.sets: dict[str, dict] = read_json(self._file, {})
        self._last_file = station.folder / "gains_last.json"
        self._last: dict[str, dict[str, dict]] = read_json(self._last_file, {})      # that each source had, other than the defaults
        self.forget()

    @property
    def commands(self):
        return {"read_gains": self.read, "write_gains": self.write}

    def forget(self) -> None:
        self.board: dict[str, dict | None] = {axis: None for axis in AXES}

    def meet(self) -> None:
        self.read()

    def heard(self, message: object) -> None:
        if isinstance(message, m.PidGains) and message.axis < 2:
            self.board[AXES[message.axis]] = {name: _shortest(getattr(message, name)) for name in DEFAULTS}
            source = self.station.source
            if source in ("serial", "sim") and None not in self.board.values() and not self._defaults and self._last.get(source) != self.board:
                self._last[source] = dict(self.board)
                self._keep()

    @property
    def _defaults(self) -> bool:
        return all(gains == DEFAULTS for gains in self.board.values())

    @property
    def forgotten(self) -> dict[str, dict] | None:
        """What the board had before it was switched off, while it has only what its firmware starts with."""
        return self._last.get(self.station.source) if self._defaults else None

    def _keep(self) -> None:
        try:
            write_json(self._last_file, self._last)
        except OSError:
            pass    # it is only a convenience

    def read(self) -> str:
        for axis in (0, 1):
            self.do(m.CmdPidGet(axis))
        return "Read from the board"

    def write(self, x: dict | None = None, y: dict | None = None) -> str:
        wanted = {axis: self._checked(gains, axis) for axis, gains in (("x", x), ("y", y)) if gains is not None}
        if not wanted:
            raise Refused("There is nothing to write.")
        for axis, gains in wanted.items():
            self.do(m.CmdPidSet(AXES.index(axis), **gains))
        self.read()     # what counts is what the board has now
        for axis, gains in wanted.items():
            if any(not math.isclose(self.board[axis][name], value, rel_tol=1e-6, abs_tol=1e-9) for name, value in gains.items()):
                raise Refused(f"The board has other gains for {axis.upper()} now than the ones that were written. Read them and try again.")
        if self._defaults:      # on purpose, so there is nothing to bring back
            self._last.pop(self.station.source, None)
            self._keep()
        return "Written, and read back the same. The board forgets them when it is switched off."

    def _checked(self, gains: dict, axis: str) -> dict[str, float]:
        if not isinstance(gains, dict) or set(gains) != set(DEFAULTS):
            raise Refused(f"The gains of {axis.upper()} have to be kp, ki and kd.")
        return {name: number(value, f"{name} of {axis.upper()}", 0.0, 100.0) for name, value in gains.items()}

    # --- sets on this computer ---------------------------------------------------------------------------------------

    def keep(self, name: str, x: dict, y: dict) -> None:
        name = name.strip()
        if not 0 < len(name) <= 60:
            raise Refused("Give the set a name of up to 60 characters.")
        self.sets[name] = {"x": self._checked(x, "x"), "y": self._checked(y, "y"), "saved": date.today().isoformat()}
        write_json(self._file, self.sets)

    def drop(self, name: str) -> None:
        if self.sets.pop(name, None) is None:
            raise KeyError(name)
        write_json(self._file, self.sets)

    def view(self) -> dict:
        return {**self.board, "defaults": DEFAULTS, "forgotten": self.forgotten, "sets": [{"name": name, **values} for name, values in sorted(self.sets.items())]}


def _shortest(value: float) -> float:
    """0.8 went through 32 bits and came back as 0.800000011920929."""
    return float(f"{value:.6g}") if math.isfinite(value) else 0.0
