"""A stand-in for the flight simulator that takes milliseconds: a point mass whose nose follows the airflow.

It answers to the episode parameters it knows, and returns the same kind of flights.
"""

from __future__ import annotations

import numpy as np

from ember_sim.core.constants import G0
from ember_sim.core.params import EpisodeParams
from ember_sim.sim.result import Flight, FlightEvent
from ember_sim.spec import SimulationSpec

STEP, RAIL, LONGEST = 0.04, 1.2, 10.0       # s, m, s
THRUST, BURN, DRY, PROPELLANT, DRAG = 28.0, 1.6, 0.35, 0.03, 4.5e-4      # N, s, kg, kg, kg/m


class PointMass:
    def __init__(self, wind: tuple[float, float] = (0.0, 0.0), lean: tuple[float, float] = (0.0, 0.0), curve: float = 0.0):
        """``wind`` toward east and north (m/s), ``lean`` of the rail (rad) as ``launch_tilt`` counts it, and by how
        much the thrust falls off during the burn, which no parameter can express."""
        self.settings = SimulationSpec()
        self.wind, self.lean, self.curve = wind, lean, curve
        self.flown = 0

    def fly(self, ep: EpisodeParams) -> list[Flight]:
        get = lambda name: getattr(ep, name).numpy()  # noqa: E731
        n, end = ep.batch, min(self.settings.t_max, LONGEST)
        self.flown += n
        stretch, delay = get("burn_time_scale")[:, 0], get("ignition_delay")[:, 0]
        dry, drag = DRY * get("dry_mass_scale")[:, 0], DRAG * (get("ca_scale") * get("density_scale"))[:, 0]
        wind = np.column_stack([self.wind[0] + get("wind_offset")[:, 0], self.wind[1] + get("wind_offset")[:, 1], np.zeros(n)])
        tilt = get("launch_tilt") + self.lean
        rail = np.column_stack([tilt[:, 1], -tilt[:, 0], np.ones(n)])       # turned about world x and y
        rail /= np.linalg.norm(rail, axis=1, keepdims=True)

        def forces(t, x, v):        # t counts from the first thrust, so that a delay shifts a flight and does nothing else
            clock = t / stretch
            share = np.clip(clock / BURN, 0.0, 1.0)
            burning = np.clip(clock / 0.04, 0.0, 1.0) * np.clip((BURN - clock) / 0.08, 0.0, 1.0)
            thrust = THRUST * get("thrust_scale")[:, 0] / stretch * burning * (1.0 + self.curve * (0.5 - share))
            mass, air = dry + PROPELLANT * (1.0 - share), v - wind
            speed = np.linalg.norm(air, axis=1, keepdims=True)
            guided = (x * rail).sum(axis=1, keepdims=True) < RAIL
            nose = np.where(guided, rail, air / np.maximum(speed, 1e-9))
            along = np.where(guided[:, 0], (air * rail).sum(axis=1), speed[:, 0])
            axial = drag * along * np.abs(along)
            acceleration = nose * ((thrust - axial) / mass)[:, None] - [0.0, 0.0, G0]
            free = np.where(guided, (acceleration * rail).sum(axis=1, keepdims=True) * rail, acceleration)
            standing = (np.abs(v).sum(axis=1, keepdims=True) == 0.0) & (free[:, 2:] <= 0.0)
            return np.where(standing, 0.0, free), nose, thrust, mass, axial

        time, x, v = np.arange(0.0, end + 0.5 * STEP, STEP), np.zeros((n, 3)), np.zeros((n, 3))
        rows = []
        for t in time:
            a, nose, thrust, mass, axial = forces(t, x, v)
            rows.append((x, v, a, nose, thrust, mass, axial))
            middle = v + 0.5 * STEP * a
            b = forces(t + 0.5 * STEP, x + 0.5 * STEP * v, middle)[0]
            x, v = x + STEP * middle, v + STEP * b
        x, v, a, nose, thrust, mass, axial = (np.stack(c, axis=1) for c in zip(*rows))
        return [self._flight(time + delay[k], *(c[k] for c in (x, v, a, nose, thrust, mass, axial))) for k in range(n)]

    @staticmethod
    def _flight(time, x, v, a, nose, thrust, mass, axial) -> Flight:
        half = np.sqrt(np.maximum(0.5 * (1.0 + nose[:, 2]), 1e-12))     # the shortest turn from up to the nose
        quaternion = np.column_stack([-nose[:, 1] / (2 * half), nose[:, 0] / (2 * half), np.zeros(len(time)), half])
        moving = np.flatnonzero(v[:, 2] > 0.0)
        top = int(np.argmax(x[:, 2]))
        event = lambda name, k: FlightEvent(name, float(time[k]), float(x[k, 2]), float(np.linalg.norm(v[k])))  # noqa: E731
        events = [event("liftoff", max(moving[0] - 1, 0)), event("apogee", top)] if len(moving) else [event("no_liftoff", 0)]
        data = {
            "position": x, "altitude": x[:, 2], "velocity": v, "speed": np.linalg.norm(v, axis=1), "vertical_speed": v[:, 2], "acceleration": a,
            "load_factor": np.linalg.norm(a + [0.0, 0.0, G0], axis=1), "quaternion": quaternion, "tilt": np.arccos(np.clip(nose[:, 2], -1, 1)),
            "omega": np.zeros_like(x), "thrust": thrust, "mass": mass, "cg": np.zeros(len(time)), "axial_force": axial,
            "pressure": 101325.0 * (1.0 - x[:, 2] / 44330.8) ** 5.2559,
        }
        return Flight(time, data, events, {"apogee": float(x[top, 2]), "apogee_time": float(time[top])})
