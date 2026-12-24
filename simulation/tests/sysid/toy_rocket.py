"""A rocket that goes straight up, in a few lines of numpy: something to fit that is not the simulator."""

from __future__ import annotations

import math

import numpy as np

from ember_sim.sysid.errors import Channel, Process, motion

STEP, BLOCK, END = 0.02, 0.1, 10.0          # s: of the integration, of the values that are compared, of the flight
SPREAD = np.array([0.05, 0.10, 0.03])       # of thrust, drag and mass, as logarithms
G, THRUST, BURN, DRAG, MASS = 9.81, 60.0, 2.0, 0.0012, 0.8
CLOCK = np.arange(BLOCK / 2, END, BLOCK)
PROCESSES = {"force": Process(1.0, 1.0)}    # m/s^2


def fly(factors: np.ndarray, push: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Height and acceleration (S, n), averaged over blocks, for factors (S, 3) on thrust, drag and mass. ``push`` (m/s^2) is a force nobody knows of."""
    n = round(END / STEP)
    height, speed = np.zeros((2, len(factors)))
    heights, accelerations = np.zeros((2, n, len(factors)))
    thrust, drag, mass = factors.T
    for i in range(n):
        def acceleration(v):
            return (THRUST * thrust * (i * STEP < BURN) - DRAG * drag * v * np.abs(v)) / (MASS * mass) - G + (0.0 if push is None else push[i])

        first = acceleration(speed)
        heights[i], accelerations[i] = height, first
        middle = speed + 0.5 * STEP * first
        height, speed = height + STEP * middle, speed + STEP * acceleration(middle)
    return tuple(a.reshape(-1, round(BLOCK / STEP), len(factors)).mean(axis=1).T for a in (heights, accelerations))


def simulate(z: np.ndarray, quantities: str) -> np.ndarray:
    """What :func:`~ember_sim.sysid.fit.fit` calls: "h", "a" or both in ``quantities``."""
    height, acceleration = fly(np.exp(z * SPREAD))
    return np.hstack([{"h": height, "a": acceleration}[q] for q in quantities])


def _paths() -> dict[str, np.ndarray]:
    height, _ = fly(np.ones((1, 3)))
    felt, _, distance = motion(BLOCK, 2.0 * DRAG * np.abs(np.gradient(height[0], BLOCK)) / MASS)
    return {"h": distance, "a": felt}


PATHS = _paths()


def record(z: np.ndarray, quantities: str, rng: np.random.Generator, *, error: float = 0.0, lasting: float = 1.0,
           noise: dict[str, float] = {"h": 1.0, "a": 0.5}) -> list[Channel]:
    """A flight with an unmodelled acceleration of ``error`` m/s^2 that lasts for ``lasting`` seconds, and noisy instruments."""
    decay, push = math.exp(-STEP / lasting), np.zeros(round(END / STEP))
    x = error * rng.standard_normal()
    for i in range(len(push)):
        push[i] = x
        x = decay * x + error * math.sqrt(1 - decay**2) * rng.standard_normal()
    values = dict(zip("ha", fly(np.exp(z * SPREAD)[None], push)))
    return [Channel(q, values[q][0] + noise[q] * rng.standard_normal(len(CLOCK)), noise[q], {"force": PATHS[q]}) for q in quantities]
