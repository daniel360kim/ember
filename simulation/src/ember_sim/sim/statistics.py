"""What flights amount to: the numbers of one flight, and the statistics of a batch.

The Studio and the command line show these results as they are, so their names are part of the
file format of a run (``artifacts/flights.json``).
"""

from __future__ import annotations

import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.special import ndtri

from ..core.param_defs import PARAMS, param_slice
from .result import Flight, FlightEvent

# --- one flight -----------------------------------------------------------------------------------

Outcome = Literal["landed", "ballistic", "lost_control", "no_liftoff", "timeout", "ended", "failed"]
#: Those of flights in which nothing went wrong for as long as they were followed.
WENT_WELL = ("landed", "ended")

#: Speed, m/s, up to which even the thin canopy of a model rocket opens without harm.
GENTLE = 15.0
#: Speed, m/s, up to which a touchdown is a landing without any canopy: on a motor, as ``LandingTask.touchdown_speed`` asks in training.
SOFT = 2.0
#: Seconds by which the sample at an event may miss it, because of rounding.
_AT_ONCE = 1e-6

#: The numbers a flight is judged by, in the order in which they are shown.
HEADLINES = (
    "apogee", "apogee_time", "max_speed", "max_mach", "max_dynamic_pressure", "max_acceleration", "burnout_time", "burnout_altitude", "max_tilt", "max_alpha",
    "min_stability", "max_stability", "rail_exit_speed", "deployment_speed", "deployment_delay", "landing_speed", "flight_time", "drift", "landing_east",
    "landing_north",
)


def outcome(events: Sequence[FlightEvent]) -> Outcome:
    """How a flight ended, in one word, from its events.

    landed        came down with a recovery device open, or touched down softly on its motor
    ballistic     hit the ground without either
    lost_control  the nose dropped below the horizon under thrust, whatever followed
    no_liftoff    never left the pad or rail
    timeout       still in the air when the simulation gave up
    failed        the integration could not go on
    ended         stopped before the landing, as the settings ask
    """
    names = {e.name for e in events}
    for name in ("failed", "lost_control", "no_liftoff", "timeout"):
        if name in names:
            return name
    if "landing" in names:
        return "ballistic" if crash(events) else "landed"
    return "ended"


def crash(events: Sequence[FlightEvent]) -> FlightEvent | None:
    """The touchdown, if nothing has slowed the rocket down."""
    if any(e.name == "deploy" for e in events):
        return None
    return next((e for e in events if e.name == "landing" and e.speed > SOFT), None)


def derived_events(times: np.ndarray, data: Mapping[str, np.ndarray]) -> list[FlightEvent]:
    """Events that are read off the channels: maximum speed and dynamic pressure, and loss of control.

    Control counts as lost when the nose drops below the horizon while a motor pushes.
    """
    at = lambda name, i, detail="": FlightEvent(name, float(times[i]), float(data["altitude"][i]), float(data["speed"][i]), detail)  # noqa: E731
    found = [at("max_speed", int(np.argmax(data["speed"])))]
    if "dynamic_pressure" in data:
        found.append(at("max_q", int(np.argmax(data["dynamic_pressure"]))))
    pushing = data["thrust"] > 0.05 * data["thrust"].max()
    lost = np.flatnonzero(pushing & (data["tilt"] > 0.5 * np.pi))
    if len(lost):
        found.append(at("lost_control", int(lost[0]), "nose below the horizon under thrust"))
    return found


def headline_numbers(times: np.ndarray, data: Mapping[str, np.ndarray], events: Sequence[FlightEvent]) -> dict[str, float]:
    """The numbers named in ``HEADLINES``, in SI units, NaN for what did not happen.

    ==============================  ================================================================
    apogee, apogee_time             greatest height of the centre of gravity above the launch site
    max_speed, max_mach,
    max_dynamic_pressure            over the whole flight
    max_acceleration                until apogee, so without the jerk of the parachute
    burnout_time, burnout_altitude  of the last motor to burn out before apogee
    max_tilt                        angle between the long axis of the rocket and the vertical, rad, while it is
                                    :func:`under_power`
    min_stability, max_stability    likewise, static margin in calibres
    max_alpha                       likewise, angle of attack in rad. A rocket leaves a pad at no speed, and any wind comes
                                    from the side then, so there it counts from a tenth of the highest dynamic pressure on
    rail_exit_speed                 when the rail lets go
    deployment_speed                when the first recovery device opens
    deployment_delay                from the apogee until then, negative before it
    landing_speed, flight_time      at touchdown; time counts from the ignition command
    landing_east, landing_north,
    drift                           where it came down, and how far that is from the pad
    ==============================  ================================================================
    """
    out = dict.fromkeys(HEADLINES, math.nan)
    if len(times) == 0:
        return out
    first: dict[str, FlightEvent] = {}
    for e in events:
        first.setdefault(e.name, e)
    top = int(np.argmax(data["altitude"]))
    out["apogee"], out["apogee_time"] = float(data["altitude"][top]), float(times[top])
    for name, channel in (("max_speed", "speed"), ("max_mach", "mach"), ("max_dynamic_pressure", "dynamic_pressure")):
        if channel in data:
            out[name] = float(data[channel].max())
    out["max_acceleration"] = float(np.linalg.norm(data["acceleration"][times <= times[top]], axis=-1).max())
    if (burnout := _last_burnout(events, times[top])) is not None:
        out["burnout_time"], out["burnout_altitude"] = burnout.time, burnout.altitude
    if "no_liftoff" not in first:
        out.update(_boost_numbers(data, under_power(times, data, events), guided="rail_exit" in first))
    for name, event in (("rail_exit_speed", "rail_exit"), ("deployment_speed", "deploy"), ("landing_speed", "landing")):
        if event in first:
            out[name] = first[event].speed
    if "deploy" in first:
        out["deployment_delay"] = first["deploy"].time - out["apogee_time"]
    if "landing" in first:
        east, north = (float(v) for v in data["position"][-1, :2])
        out.update(flight_time=first["landing"].time, landing_east=east, landing_north=north, drift=math.hypot(east, north))
    return out


def hard_opening(event: FlightEvent, apogee_time: float) -> str:
    """What to say about a recovery device that opens faster than ``GENTLE``."""
    after = event.time - apogee_time
    return (f"{event.detail!r} opens at {event.speed:.0f} m/s, {abs(after):.1f} s {'after' if after >= 0 else 'before'} the apogee; "
            f"a thin canopy may tear from {GENTLE:.0f} m/s on")


def under_power(times: np.ndarray, data: Mapping[str, np.ndarray], events: Sequence[FlightEvent]) -> np.ndarray:
    """(T,) bool, the samples from leaving the pad or rail to the last burnout on the way up, both included. Without a burnout, up to the top."""
    top = times[np.argmax(data["altitude"])]
    start = max((e.time for e in events if e.name in ("liftoff", "rail_exit")), default=times[0])
    end = top if (burnout := _last_burnout(events, top)) is None else burnout.time
    return (times >= start - _AT_ONCE) & (times <= end + _AT_ONCE)


def _last_burnout(events: Sequence[FlightEvent], top: float) -> FlightEvent | None:
    """The last one before the rocket is at its highest point."""
    return max((e for e in events if e.name == "burnout" and e.time <= top), key=lambda e: e.time, default=None)


def _boost_numbers(data: Mapping[str, np.ndarray], boost: np.ndarray, *, guided: bool) -> dict[str, float]:
    """``guided``: by a rail, which it left at some speed."""
    if not boost.any():
        return {}
    out = {"max_tilt": float(data["tilt"][boost].max())}
    if "alpha" in data:
        margin, pressure = data["stability"][boost], data["dynamic_pressure"]
        felt = boost if guided else boost & (pressure >= 0.1 * pressure[boost].max())
        out.update(max_alpha=float(data["alpha"][felt].max()), min_stability=float(margin.min()), max_stability=float(margin.max()))
    return out


def summary_row(flight: Flight) -> dict[str, Any]:
    """One entry of ``flights.json``: headline numbers, outcome and the dispersed parameters."""
    return {"outcome": outcome(flight.events), **flight.summary, "parameters": flight.parameters}


# --- a batch ----------------------------------------------------------------------------------------

PERCENTILES = (5, 25, 50, 75, 95)
_LANDING_PERCENTILES = (50, 90, 95, 99)
_BAND_POINTS = 300          # instants at which altitude is compared, and by how much longer than the flights
_BAND_MARGIN = 1.5          # known at the start others may take
_LISTED = 8                 # parameters named per outcome


def batch_statistics(rows: Sequence[Mapping[str, Any]], parameters: np.ndarray, clock: np.ndarray, altitudes: np.ndarray) -> dict[str, Any]:
    """Statistics of a batch of flights, ready for JSON.

    Args:
        rows: a :func:`summary_row` per flight, the nominal one first.
        parameters: (N, P) their episode parameters (``EpisodeParams.data``).
        clock: (T,) s, from :func:`band_clock`.
        altitudes: (N, T) m, from :func:`altitude_history`.

    Returns:
        ``count``, ``outcomes``
            Number of flights, in total and for each :func:`outcome` that occurred.
        ``landed_rate``, ``landed_interval``
            Fraction with the outcome ``landed``, and the 95 % confidence interval (Wilson) of its true value
            given so many flights. Missing if the settings let the flights end before the landing.
        ``numbers``
            For every headline number that any flight has: ``nominal``, ``mean``, ``std``, ``min``,
            ``p5`` ... ``p95``, ``max`` and the ``count`` of flights that have it.
        ``landing``
            See :func:`landing_pattern`. Missing with fewer than three landings.
        ``altitude``
            ``time`` and the altitudes ``nominal``, ``p5`` ... ``p95``, until the last one is down.
            A rocket stays where it has landed.
        ``influences``
            See :func:`influences`. Besides the headline numbers it has ``went_well``, whether a flight has one of
            the outcomes ``WENT_WELL``.
    """
    kinds = [r["outcome"] for r in rows]
    table = {name: np.array([r[name] for r in rows], float) for name in HEADLINES}
    out: dict[str, Any] = {
        "count": len(rows), "outcomes": {k: kinds.count(k) for k in dict.fromkeys(sorted(kinds, key=kinds.count, reverse=True))},
        "numbers": {name: _spread(values) for name, values in table.items() if np.isfinite(values).any()},
        "altitude": altitude_bands(clock, altitudes), "influences": influences(parameters, {**table, "went_well": np.array([kind in WENT_WELL for kind in kinds], float)}),
    }
    if "ended" not in kinds:
        safe = kinds.count("landed")
        out.update(landed_rate=safe / len(rows), landed_interval=wilson_interval(safe, len(rows)))
    landed = np.isfinite(table["landing_east"])
    if landed.sum() >= 3:
        out["landing"] = landing_pattern(np.column_stack([table["landing_east"], table["landing_north"]])[landed])
    return out


def _spread(values: np.ndarray) -> dict[str, float]:
    known = values[np.isfinite(values)]
    return {
        "nominal": float(values[0]), "mean": float(known.mean()), "std": float(known.std(ddof=1)) if _differ(known) else 0.0, "min": float(known.min()),
        **{f"p{p}": float(v) for p, v in zip(PERCENTILES, np.percentile(known, PERCENTILES))}, "max": float(known.max()), "count": len(known),
    }


def _differ(values: np.ndarray) -> bool:
    """Whether these numbers in SI units differ by more than rounding errors."""
    return float(np.ptp(values)) > 1e-9 * max(1.0, float(np.abs(values).max()))


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval of a probability; unlike the usual formula it is right near 0 and 1."""
    z = float(ndtri(0.5 + 0.5 * confidence))
    share, scale = successes / trials, 1.0 + z**2 / trials
    centre = (share + z**2 / (2 * trials)) / scale
    half = z / scale * math.sqrt(share * (1 - share) / trials + z**2 / (4 * trials**2))
    return max(centre - half, 0.0), min(centre + half, 1.0)


def landing_pattern(points: np.ndarray) -> dict[str, Any]:
    """Where a batch came down, from (N, 2) landing points east and north of the pad, m.

    Returns:
        ``mean`` (2,) m and ``covariance`` (2, 2) m^2.
        ``ellipses`` for 1, 2 and 3 ``sigma``: half axes ``semi_major`` and ``semi_minor`` in m, the
        compass direction ``azimuth_deg`` of the long axis, and the ``probability`` that a normal
        distribution lands inside, which in two dimensions is 0.39, 0.86 and 0.99.
        ``radii``: m around the mean that contain 50 (the "circular error probable"), 90, 95 and
        99 percent of the landings, whatever their distribution.
    """
    mean, covariance = points.mean(0), np.cov(points.T)
    (minor, major), axes = np.linalg.eigh(covariance)
    azimuth = math.degrees(math.atan2(axes[0, 1], axes[1, 1])) % 180.0
    ellipse = lambda k: {  # noqa: E731
        "sigma": k, "semi_major": k * math.sqrt(max(major, 0.0)), "semi_minor": k * math.sqrt(max(minor, 0.0)), "azimuth_deg": azimuth,
        "probability": 1.0 - math.exp(-0.5 * k**2),
    }
    distance = np.linalg.norm(points - mean, axis=1)
    return {
        "mean": mean.tolist(), "covariance": covariance.tolist(), "ellipses": [ellipse(k) for k in (1, 2, 3)],
        "radii": {f"p{p}": float(r) for p, r in zip(_LANDING_PERCENTILES, np.percentile(distance, _LANDING_PERCENTILES))},
    }


# -- altitude against time ----------------------------------------------------------------


def band_clock(flights: Sequence[Flight]) -> np.ndarray:
    """Common instants, s, for these flights and others that may take somewhat longer."""
    return np.linspace(0.0, _BAND_MARGIN * max((f.time[-1] for f in flights if len(f.time)), default=1.0), _BAND_POINTS)


def altitude_history(flight: Flight, clock: np.ndarray) -> np.ndarray:
    """Altitude at the instants of ``clock``: constant after landing, NaN after any other end."""
    if len(flight.time) == 0:
        return np.full(len(clock), np.nan)
    return np.interp(clock, flight.time, flight.data["altitude"], right=None if flight.event("landing") else np.nan)


def altitude_bands(clock: np.ndarray, altitudes: np.ndarray) -> dict[str, list[float]]:
    changes = np.flatnonzero((np.abs(np.diff(altitudes, axis=1)) > 0).any(0))
    end = changes[-1] + 2 if len(changes) else len(clock)
    shown = np.flatnonzero(np.isfinite(altitudes[:, :end]).any(0))
    ordered, bands = np.sort(altitudes[:, shown], axis=0), np.empty((len(PERCENTILES), len(shown)))     # NaN comes last
    known = np.isfinite(ordered).sum(0)
    for count in np.unique(known):      # all instants at which so many are known in one go; np.nanpercentile takes them one by one
        bands[:, known == count] = np.percentile(ordered[:count, known == count], PERCENTILES, axis=0)
    return {"time": clock[shown].tolist(), "nominal": altitudes[0, shown].tolist(), **{f"p{p}": band.tolist() for p, band in zip(PERCENTILES, bands)}}


# -- what matters --------------------------------------------------------------------------


def influences(parameters: np.ndarray, outcomes: Mapping[str, np.ndarray]) -> dict[str, list[dict[str, Any]]]:
    """Which episode parameters go together with each outcome, strongest first.

    Measured by Spearman's rank correlation, which finds any monotonic relation. A parameter with
    several components enters with each of them and with the length of its deviation from nominal,
    because a sideways disturbance usually matters by its size and not by its direction.

    Returns:
        For each outcome a list of ``{"parameter", "component", "correlation"}``, where
        ``component`` is an index, "magnitude" or None for a scalar. Correlations that chance alone
        would produce in one batch out of twenty are left out.
    """
    features = _features(parameters)
    found: dict[str, list[dict[str, Any]]] = {}
    if not features:
        return found
    columns = np.column_stack([v for _, _, v in features])
    for name, values in outcomes.items():
        known = np.isfinite(values)
        if known.sum() < 10 or not _differ(values[known]):
            continue
        r = _rank_correlation(columns[known], values[known])
        by_chance = ndtri(1.0 - 0.025 / len(features)) / math.sqrt(known.sum() - 1)
        strongest = [i for i in np.argsort(-np.abs(r)) if abs(r[i]) > by_chance][:_LISTED]
        if strongest:
            found[name] = [{"parameter": features[i][0], "component": features[i][1], "correlation": float(r[i])} for i in strongest]
    return found


def _features(parameters: np.ndarray) -> list[tuple[str, int | str | None, np.ndarray]]:
    """The parameters that differ between flights, as (name, component, values)."""
    out: list[tuple[str, int | str | None, np.ndarray]] = []
    for p in PARAMS:
        values = parameters[:, param_slice(p.name)]
        if p.name == "gust_seed" or np.ptp(values, axis=0).max() == 0.0:
            continue        # the seed names a pattern of gusts; its value means nothing
        if p.size == 1:
            out.append((p.name, None, values[:, 0]))
        else:
            out += [(p.name, i, values[:, i]) for i in range(p.size) if np.ptp(values[:, i]) > 0.0]
            out.append((p.name, "magnitude", np.linalg.norm(values - p.nominal, axis=1)))
    return out


def _rank_correlation(columns: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Spearman's coefficient of every column (N, F) with ``values`` (N,)."""
    from scipy.stats import rankdata    # takes half a second to load

    ranks, target = rankdata(columns, axis=0), rankdata(values)
    ranks, target = ranks - ranks.mean(0), target - target.mean()
    spread = np.linalg.norm(ranks, axis=0) * np.linalg.norm(target)
    return np.divide(target @ ranks, spread, out=np.zeros(columns.shape[1]), where=spread > 0)
