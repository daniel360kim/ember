"""Numbers over time. ``types.ts`` of the web application names the columns."""

from __future__ import annotations

import numpy as np

FAST = ("t", "altitude", "climb", "tilt", "lean_x", "lean_y", "spin", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z", "gimbal_x", "gimbal_y",
        "qx", "qy", "qz", "qw", "phase")
SLOW = ("t", "battery", "v6", "v5", "v3", "temperature", "loop", "board_climb")


class Table:
    """Rows that are only ever added. Readers keep their place, counted from the first row that ever was."""

    def __init__(self, columns: tuple[str, ...], limit: int) -> None:
        self.columns, self.limit = columns, limit
        self._rows = np.empty((min(4096, limit), len(columns)))
        self._length = 0
        self._dropped = 0

    @property
    def end(self) -> int:
        return self._dropped + self._length

    def append(self, row: tuple[float, ...]) -> None:
        if self._length == len(self._rows):
            if self._length < self.limit:
                self._rows = np.concatenate([self._rows, np.empty((min(self._length, self.limit - self._length), len(self.columns)))])
            else:   # the older half goes; it is in the recording
                keep = self._length // 2
                self._rows[:keep] = self._rows[self._length - keep:self._length]
                self._dropped += self._length - keep
                self._length = keep
        self._rows[self._length] = row
        self._length += 1

    def gap(self, t: float) -> None:
        """Curves are not joined across this."""
        if self._length:
            self.append((t, *[np.nan] * (len(self.columns) - 1)))

    def since(self, place: int, most: int) -> tuple[int, dict[str, np.ndarray]]:
        """Up to ``most`` rows from ``place`` on, and the place to go on from."""
        start = max(place, self._dropped)
        stop = min(self.end, start + most)
        rows = self._rows[start - self._dropped:stop - self._dropped]
        return stop, {name: rows[:, k].copy() for k, name in enumerate(self.columns)}

    def last(self, seconds: float) -> dict[str, np.ndarray]:
        """The newest rows, back to ``seconds`` before the last one."""
        rows = self._rows[:self._length]
        if len(rows):
            rows = rows[np.searchsorted(rows[:, 0], rows[-1, 0] - seconds):]
        return {name: rows[:, k].copy() for k, name in enumerate(self.columns)}
