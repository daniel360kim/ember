"""A first-order low-pass that runs many times between two control ticks.

Sensors filter and sample far faster than the control loop runs. Stepping through every sample
would multiply the cost of a flight for nothing: with the input taken as a straight line between
ticks, and the noise as white ahead of the filter, all steps of a tick add up to a closed form.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LowPass:
    """What the filter does over one control tick, from input ``u0``, output ``y0`` to ``u1``, ``y1``::

        y1      = decay y0 + old u0 + new u1 + e1
        mean(y) = mean(u) + lead (u1 - u0) - lag (y1 - y0) + e2

    ``mean(y)`` averages the samples taken since the last tick, ``mean(u)`` is the true time average
    of the input. For noise with an RMS of 1 at the output, ``e1 = latest z1`` and
    ``e2 = shared z1 + rest z2``, where ``z1`` and ``z2`` are independent standard normal numbers.
    """

    decay: float
    old: float
    new: float
    lead: float
    lag: float
    latest: float
    shared: float
    rest: float

    @property
    def mean_rms(self) -> float:
        """RMS of the mean over a tick of the noise ahead of the filter, if the noise behind it has an RMS of 1."""
        return math.hypot(self.shared, self.rest)

    @classmethod
    def over_tick(cls, time_constant: float, dt: float, samples: int = 1) -> "LowPass":
        """
        Args:
            time_constant: s; 0 lets everything through.
            dt: control tick, s.
            samples: evenly spaced samples per tick, the last of them at the tick itself.
        """
        step = math.exp(-dt / samples / time_constant) if time_constant > 0 else 0.0
        decay = step**samples
        ramp = time_constant / dt * (1 - decay)
        lag = step / ((1 - step) * samples)
        variance = (1 + step) / ((1 - step) * samples)      # of e2
        latest = math.sqrt(1 - decay**2)
        shared = variance * (1 - decay) / latest
        return cls(
            decay=decay, old=ramp - decay, new=1 - ramp, lead=0.5 / samples - time_constant / dt + lag, lag=lag,
            latest=latest, shared=shared, rest=math.sqrt(max(variance - shared**2, 0.0)),
        )
