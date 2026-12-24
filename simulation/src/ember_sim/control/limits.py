"""What keeps a control loop from having larger margins, in numbers that point at a remedy.

``control.analysis`` says how much a loop can take. This module says why it is not more:

* :func:`stable_gains`: by which factor the gains would have to change, also for a loop that is unstable.
* :func:`phase_budget`: who takes the phase that the controller gains at unit gain. Servo lag, delay and
  sampling can be bought away; an airframe that falls over cannot.
* :func:`burn_facts`: thrust, airspeed, what the nozzle can do and what the air does against it, along the burn.
* :func:`growth`: how much a small tilt grows while the loop is unstable. For a tenth of a second at the thrust
  peak that may be nothing to worry about.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..core.state import S
from .analysis import LoopModel, RoundTrip, Surroundings, one_channel
from .linearize import ATTITUDE, RATE, delay_taps, reference_plant

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle
    from ..spec.vehicle import Gimbal

_FACTORS = np.geomspace(1 / 32, 16, 64)     # on the gains, among which stable ones are looked for
_ROUNDS = 10                                # of bisection for the edges of the range


# --- gains ---------------------------------------------------------------------------------------------


def stable_gains(trip: RoundTrip) -> tuple[float, float]:
    """Range of factors on everything the controller commands for which the loop is stable: the one around 1, or
    else the nearest one. NaN if no factor from 1/32 to 16 makes it stable; an end of the range that lies
    beyond is given as that limit."""
    push = trip.b @ trip.c

    def stable(k: np.ndarray) -> np.ndarray:
        return np.abs(np.linalg.eigvals(trip.a + k[:, None, None] * push)).max(axis=1) < 1.0 - 1e-9

    good = stable(_FACTORS)
    if not good.any():
        return math.nan, math.nan
    nearest = np.flatnonzero(good)[np.abs(np.log(_FACTORS[good])).argmin()]
    low, high = nearest, nearest
    while low > 0 and good[low - 1]:
        low -= 1
    while high < len(good) - 1 and good[high + 1]:
        high += 1

    def edge(inside: int, step: int) -> float:
        if not 0 <= inside + step < len(good):
            return float(_FACTORS[inside])
        inner, outer = _FACTORS[inside], _FACTORS[inside + step]
        for _ in range(_ROUNDS):
            middle = math.sqrt(inner * outer)
            inner, outer = (middle, outer) if stable(np.array([middle]))[0] else (inner, middle)
        return float(inner)

    return edge(low, -1), edge(high, 1)


def growth(time: np.ndarray, rate: np.ndarray) -> float:
    """By how much the fastest growing motion of a loop grows during the times in which it is unstable, given the
    ``growth_rate`` (1/s) at each ``time``."""
    return math.exp(np.trapezoid(np.maximum(np.nan_to_num(rate), 0.0), time))


# --- phase ---------------------------------------------------------------------------------------------


def phase_budget(model: LoopModel, i: int, gimbal: "Gimbal", delay: float) -> dict[str, float] | None:
    """Where the phase margin at instant ``i`` comes from; None if the loop gain never is one.

    A tilt answers the nozzle half a turn late, because it takes two integrations. Without anything else the
    margin would be zero. What else there is, in deg, positive if it adds to the margin:

    ``controller``
        gained by reacting to the rate and not only to the tilt; includes what the attitude filter does
    ``servo``, ``delay``, ``sampling``
        taken by the lag of the servo, by the transport ``delay`` (s) and by holding every command for a tick
    ``airframe``
        the rest: aerodynamic damping, reaction of the swinging motor

    ``margin`` is their sum, the phase margin of the channel that has less, and ``frequency`` (rad/s) where it is taken.
    """
    trip = model.round_trip(i)
    at, channel = min(_crossings(trip), key=lambda found: abs(_margin(trip, *found)), default=(None, 0))
    if at is None:
        return None
    margin = _margin(trip, at, channel)
    tilt = np.eye(len(model.states))[[model.states.index(name) for name in ATTITUDE]]
    rocket = RoundTrip(model.dt, model.a[i], model.b[i], tilt).transfer(np.array([at]))[0, channel, channel]     # - tilt per command
    taps = delay_taps(delay, model.dt)
    parts = {
        "servo": _degrees(_servo(gimbal, at)),
        "delay": _degrees(taps @ np.exp(-1j * model.dt * at * np.arange(len(taps)))),
        "sampling": -math.degrees(0.5 * model.dt * at),
    }
    controller = _wrapped(margin - _degrees(rocket))
    return {"frequency": at, "margin": margin, "controller": controller, **parts, "airframe": _wrapped(margin - controller - sum(parts.values()))}


def _crossings(trip: RoundTrip) -> list[tuple[float, int]]:
    """Frequencies (rad/s) of unit gain, each with its channel."""
    w = np.geomspace(0.05, math.pi / trip.dt, 2000)
    loop, found = trip.transfer(w), []
    for channel in (0, 1):
        with np.errstate(divide="ignore"):      # a controller may do nothing at all
            gain = np.log(np.abs(one_channel(loop, channel)))
        k = np.flatnonzero(np.diff(np.signbit(gain)))
        found += [(float(f), channel) for f in w[k] * (w[k + 1] / w[k]) ** (gain[k] / (gain[k] - gain[k + 1]))]
    return found


def _margin(trip: RoundTrip, frequency: float, channel: int) -> float:
    return _degrees(-one_channel(trip.transfer(np.array([frequency])), channel)[0])


def _servo(gimbal: "Gimbal", frequency: float) -> complex:
    s = 1j * frequency * gimbal.time_constant
    return 1.0 / (1.0 + s) if gimbal.model == "first_order" else 1.0 / (1.0 + 2.0 * gimbal.damping_ratio * s + s**2)


def _degrees(z: complex) -> float:
    return math.degrees(np.angle(z))


def _wrapped(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


# --- the burn ---------------------------------------------------------------------------------------------


def burn_facts(vehicle: "Vehicle", around: Surroundings) -> dict[str, np.ndarray]:
    """What a controller has to deal with at each instant of ``around``.

    Returns:
        ``time`` (s), ``thrust`` (N), ``speed`` (m/s) and ``altitude`` (m) of the nominal climb;
        ``authority``: angular acceleration per angle of the nozzle, 1/s^2;
        ``tipping``: angular acceleration per tilt, 1/s^2, positive if the air turns the rocket over. Left alone, a
        tilt then doubles in about ``ln 2 / sqrt(tipping)`` seconds, and a gain below ``tipping / authority``
        cannot hold it.
    """
    flight, rocket = around.flight, around.rocket
    with torch.no_grad():
        out = reference_plant(vehicle).evaluate(flight.time, flight.state, flight.command, flight.ctx)
    return {
        "time": flight.time[:, 0].numpy(), "thrust": out.thrust.force_b[:, 2].numpy(),
        "speed": flight.state[:, S.VEL].norm(dim=-1).numpy(), "altitude": flight.state[:, S.POS][:, 2].numpy(),
        "authority": rocket.authority().mean(axis=1), "tipping": rocket.a[:, rocket.index(RATE), rocket.index(ATTITUDE)].mean(axis=1),
    }
