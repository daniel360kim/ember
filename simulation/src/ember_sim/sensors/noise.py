"""The random numbers behind the noise of the sensors, flight by flight."""

from __future__ import annotations

import zlib
from typing import Sequence

import numpy as np

_TICKS = 256            # control ticks whose numbers are drawn together
_KEPT = 8               # such blocks held in memory, 32 kB each for one flight with an IMU and a barometer
_PURPOSE = zlib.crc32(b"sensor noise")      # keeps these numbers apart from others made of the same seed


class FlightNoise:
    """Standard normal numbers for every control tick of a batch of flights.

    They follow from the seed, the number of the flight and that of the tick, and from nothing else. A
    flight out of a large batch can therefore be flown again alone and meets the same noise.
    """

    def __init__(self, seed: int, flights: Sequence[int], draws: int, dtype: np.dtype | type = np.float64):
        """``draws`` is how many numbers a flight needs at every tick."""
        self.seed, self.flights, self.draws, self.dtype = seed % 2**32, [int(n) for n in flights], draws, dtype
        self._blocks: dict[int, np.ndarray] = {}

    def at(self, rows: np.ndarray, ticks: np.ndarray) -> np.ndarray:
        """(N, draws) numbers for tick number ``ticks[i]`` of the flight in row ``rows[i]`` of the batch."""
        return np.stack([self.coming(row, tick)[0] for row, tick in zip(rows.tolist(), ticks.tolist())])

    def coming(self, row: int, tick: int) -> np.ndarray:
        """(T, draws) numbers for the ticks of one flight from this one on, as many as lie together in memory."""
        return self._block(tick // _TICKS)[row, tick % _TICKS:]

    def _block(self, k: int) -> np.ndarray:
        if k not in self._blocks:
            if len(self._blocks) >= _KEPT:
                del self._blocks[min(self._blocks)]
            drawn = [np.random.default_rng([self.seed, _PURPOSE, n, k]).standard_normal((_TICKS, self.draws)) for n in self.flights]
            self._blocks[k] = np.stack(drawn).astype(self.dtype, copy=False)
        return self._blocks[k]
