"""The saved flights of a batch on a common clock: for percentile bands, and to draw all of them at once."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np


def ensemble(files: Sequence[Path], channels: Sequence[str], points: int, end: float | None = None) -> dict[str, np.ndarray]:
    """Channels of ``sim.result.Flight`` files at ``points`` common instants from 0 to ``end``.

    Returns:
        ``time`` (T,) s, and each channel that was recorded as (flight, T) or (flight, T, component).
        NaN stands where a flight had ended. Without ``end`` the clock covers the longest flight.
    """
    if end is None:
        end = max((_duration(path) for path in files), default=0.0)
    clock = np.linspace(0.0, end, points)
    flights = [_sampled(path, tuple(channels), points, end) for path in files]
    recorded = [c for c in channels if any(c in f for f in flights)]
    found: dict[str, np.ndarray] = {"time": clock}
    for channel in recorded:
        shape = next(f[channel].shape for f in flights if channel in f)
        found[channel] = np.stack([f.get(channel, np.full(shape, np.nan, np.float32)) for f in flights])
    return found


# A saved flight never changes. A batch that is watched while it grows asks for the same ones again and again.


@lru_cache(maxsize=4096)
def _duration(path: Path) -> float:
    with np.load(path, allow_pickle=False) as z:
        return float(z["time"][-1]) if len(z["time"]) else 0.0


@lru_cache(maxsize=4096)
def _sampled(path: Path, channels: tuple[str, ...], points: int, end: float) -> dict[str, np.ndarray]:
    clock = np.linspace(0.0, end, points)
    with np.load(path, allow_pickle=False) as z:
        time, data = z["time"], {c: z[f"d_{c}"] for c in channels if f"d_{c}" in z.files}
    if len(time) == 0:
        return {}
    column = lambda y: np.interp(clock, time, y, right=np.nan).astype(np.float32)  # noqa: E731
    return {c: column(v) if v.ndim == 1 else np.stack([column(y) for y in v.T], axis=-1) for c, v in data.items()}
