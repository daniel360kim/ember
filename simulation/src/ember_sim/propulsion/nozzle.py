"""Quasi-one-dimensional gas flow through a conical rocket nozzle.

Notation: ``p_c`` chamber (stagnation) pressure, ``p_a`` ambient pressure, ``gamma`` ratio
of specific heats of the exhaust, which is treated as a perfect gas of frozen composition.
All functions accept arrays.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

GAS_CONSTANT = 8.314462618  # J/(mol K)


def pressure_ratio(mach, gamma: float):
    """Static over stagnation pressure at a Mach number (isentropic flow)."""
    return (1.0 + 0.5 * (gamma - 1.0) * np.square(mach)) ** (-gamma / (gamma - 1.0))


def mach_at_pressure(ratio, gamma: float):
    """Mach number at which static over stagnation pressure is ``ratio``; 0 for ``ratio >= 1``."""
    t = np.maximum(np.asarray(ratio, float), 1e-300) ** (-(gamma - 1.0) / gamma)
    return np.sqrt(np.maximum(t - 1.0, 0.0) * 2.0 / (gamma - 1.0))


def throat_area_fraction(mach, gamma: float):
    """``A* / A``: 0 at rest, 1 at Mach 1. Also mass flux relative to sonic flow."""
    t = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * np.square(mach))
    return mach * t ** (-(gamma + 1.0) / (2.0 * (gamma - 1.0)))


def supersonic_mach(area_ratio: float, gamma: float) -> float:
    """Mach number where a nozzle has expanded to ``area_ratio = A / A_throat >= 1``."""
    if area_ratio <= 1.0:
        return 1.0
    return brentq(lambda m: throat_area_fraction(m, gamma) - 1.0 / area_ratio, 1.0, 100.0, xtol=1e-12)


def characteristic_velocity(temperature: float, molar_mass: float, gamma: float) -> float:
    """``c* = p_c A_t / mdot`` in m/s for choked flow of a perfect gas (Sutton and Biblarz, ch. 3)."""
    choked = gamma * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (gamma - 1.0))
    return math.sqrt(GAS_CONSTANT * temperature / molar_mass / choked)


def throat_length_efficiency(efficiency: float, length: float, diameter: float) -> float:
    """Thrust-coefficient efficiency of a straight-cut throat of finite length.

    ``efficiency - 0.0333 L/D`` below ``L/D = 0.45``, and no better than 0.905 beyond. From
    C. Rogers, "Departures from Ideal Performance for Conical Nozzles and Bell Nozzles", High
    Power Rocketry magazine, known here only through a forum repost of its equations.
    """
    aspect = length / diameter
    return min(efficiency, 0.905) if aspect >= 0.45 else efficiency - 0.0333 * aspect


class Nozzle:
    """Mass flow and thrust at any chamber pressure, from ignition to the end of tail-off.

    The flow is followed to an *effective exit*, and thrust is the momentum flux plus the
    pressure force there. Three cases join continuously:

      * below the critical pressure ratio the throat is subsonic and discharges at ``p_a``;
      * above it the jet leaves the wall where the pressure has fallen to
        ``p / p_a = (1.88 M - 1)^-0.64`` (separation criterion of R. Schmucker, NASA TM-77396);
      * once that point has moved to the exit plane, the nozzle flows full.

    Without the middle case an over-expanded nozzle would show negative thrust in tail-off.

    Args:
        throat_area, exit_area: m^2.
        gamma: ratio of specific heats of the exhaust.
        c_star: characteristic velocity, m/s.
        divergence: exit cone half angle, rad. Momentum thrust is multiplied by
            ``(1 + cos(divergence)) / 2`` (Malina's factor for conical source flow).
        efficiency: actual over ideal thrust coefficient.
    """

    def __init__(self, throat_area: float, exit_area: float, gamma: float, c_star: float, divergence: float = 0.0, efficiency: float = 1.0):
        if exit_area < throat_area:
            raise ValueError("nozzle exit is smaller than its throat; check exit_diameter and throat_diameter")
        self.throat_area, self.exit_area = throat_area, exit_area
        self.gamma, self.c_star = gamma, c_star
        self.divergence_factor = 0.5 * (1.0 + math.cos(divergence))
        self.efficiency = efficiency
        self.exit_mach = supersonic_mach(exit_area / throat_area, gamma)
        # Chamber pressure ratio at which the jet separates at a given Mach number. It rises
        # with Mach number, so it can be inverted by interpolation.
        self._mach = np.linspace(1.0, self.exit_mach, 200)
        self._separates_at = (1.88 * self._mach - 1.0) ** -0.64 / pressure_ratio(self._mach, gamma)

    def effective_exit_mach(self, p_c, p_a: float):
        ratio = np.asarray(p_c, float) / p_a
        subsonic = mach_at_pressure(1.0 / np.maximum(ratio, 1.0), self.gamma)
        return np.where(subsonic < 1.0, subsonic, np.interp(ratio, self._separates_at, self._mach))

    def mass_flow(self, p_c, p_a: float):
        """kg/s; ``p_c A_t / c*`` when choked."""
        throat = np.minimum(self.effective_exit_mach(p_c, p_a), 1.0)
        return p_c * self.throat_area / self.c_star * throat_area_fraction(throat, self.gamma)

    def exit_pressure(self, p_c, p_a: float):
        """Static pressure at the effective exit, Pa."""
        return p_c * pressure_ratio(self.effective_exit_mach(p_c, p_a), self.gamma)

    def thrust(self, p_c, p_a: float):
        """Newtons, at ambient pressure ``p_a``."""
        mach = self.effective_exit_mach(p_c, p_a)
        p_e = p_c * pressure_ratio(mach, self.gamma)
        area = self.throat_area / throat_area_fraction(np.maximum(mach, 1.0), self.gamma)
        momentum = self.divergence_factor * self.gamma * np.square(mach) * p_e
        return self.efficiency * area * (momentum + p_e - p_a)


def ideal_exit_area(thrust: float, p_c: float, p_a: float, gamma: float) -> float:
    """Exit area, m^2, of the loss-free nozzle that makes ``thrust`` with ``p_exit = p_a``."""
    mach = float(mach_at_pressure(p_a / p_c, gamma))
    return thrust / (gamma * mach**2 * p_a)
