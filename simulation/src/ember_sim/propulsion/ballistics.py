r"""Internal ballistics: thrust of a motor computed from its propellant, grains and nozzle.

The chamber is one volume of gas at uniform pressure ``p`` and constant flame temperature
``T``. With burned depth ``x``, burning area ``A_b(x)``, burn rate ``r = a p^n`` (St Robert)
and free volume ``V``, conservation of gas mass ``p V / (R T)`` reads

  d(p V)/dt = R T (rho A_b r - mdot_nozzle),     dV/dt = A_b r,     dx/dt = r

Away from ignition and burnout the pressure sits on the quasi-steady solution
``p = (rho a c* Kn)^(1 / (1 - n))``, ``Kn = A_b / A_t``. Keeping the storage term costs little
and gives the ignition rise and the tail-off without separate models, and conserves mass.

Left out: erosive burning and the pressure drop along the port, which raise the peak pressure
of long motors with narrow ports (a common rule of thumb asks for ``port_to_throat`` above 2),
throat erosion, dependence of burn rate on grain temperature, and the igniter, which is
replaced by lighting the whole surface at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp, trapezoid

from ..core.constants import P_SL
from ..spec.vehicle import GrainMotor, PropellantSpec
from .data import MotorData, consume, tube_inertia
from .grains import BurningGrain
from .nozzle import GAS_CONSTANT, Nozzle, characteristic_velocity, throat_length_efficiency

#: The motor counts as burned out when thrust falls below this fraction of its peak. What is
#: left of the slivers then carries less than 0.1 percent of the impulse.
_BURNOUT_THRUST = 5e-3


@dataclass(frozen=True, eq=False)
class BallisticsResult:
    """What happens inside the chamber, on the same time samples as the :class:`MotorData`."""

    time: np.ndarray            # (N,) s
    burned_depth: np.ndarray    # (N,) m, regression of every burning surface
    pressure: np.ndarray        # (N,) Pa, chamber
    burning_area: np.ndarray    # (N,) m^2
    kn: np.ndarray              # (N,) burning area over throat area
    exit_pressure: np.ndarray   # (N,) Pa, where the jet leaves the nozzle wall
    characteristic_velocity: float  # m/s
    expansion_ratio: float      # exit over throat area
    port_to_throat: float       # narrowest port over throat area at ignition; inf without a port
    volume_loading: float       # propellant over chamber volume at ignition

    @property
    def max_pressure(self) -> float:
        return float(self.pressure.max())

    @property
    def average_pressure(self) -> float:
        """Mean over the time until the propellant is burned, Pa."""
        burning = self.burning_area > 0
        return float(trapezoid(self.pressure[burning], self.time[burning]) / np.ptp(self.time[burning]))


class _Stack:
    """The grains of a motor in their case, as functions of burned depth."""

    def __init__(self, spec: GrainMotor):
        total = sum(g.count * g.length for g in spec.grains) + spec.grain_spacing * (sum(g.count for g in spec.grains) - 1)
        centre = 0.5 * spec.case_length if spec.grain_position is None else spec.grain_position
        if total > spec.case_length + 1e-9:
            raise ValueError(f"motor {spec.name!r}: the grains are {total:.4g} m long but the case only {spec.case_length:.4g} m")
        if centre - 0.5 * total < -1e-9 or centre + 0.5 * total > spec.case_length + 1e-9:
            raise ValueError(f"motor {spec.name!r}: the grains stick out of the case; check grain_position")
        if max(g.outer_diameter for g in spec.grains) > spec.case_diameter:
            raise ValueError(f"motor {spec.name!r}: a grain is wider than the case")
        self.kinds = [(BurningGrain(g), g.count) for g in spec.grains]
        self.grains = [g for g, count in self.kinds for _ in range(count)]
        # Forward grain first.
        lengths = np.array([g.initial_length for g in self.grains])
        self.centres = centre + 0.5 * total - np.cumsum(lengths) + 0.5 * lengths - spec.grain_spacing * np.arange(len(lengths))
        self.density = spec.propellant.density
        self.burnout_depth = max(g.burnout_depth for g in self.grains)
        self.bore = max(g.outer_diameter for g in spec.grains)
        self.envelope = float(sum(g.envelope_area * g.initial_length for g in self.grains))

    def volume(self, x):
        return sum(count * g.volume(x) for g, count in self.kinds)

    def burning_area(self, x):
        return sum(count * g.burning_area(x) for g, count in self.kinds)

    def mass_distribution(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """CG from the motor's aft end (N,), m, and squared gyration radii about it (N, 2), m^2.

        The spent motor gets the limits for vanishing propellant.
        """
        x = np.minimum(x, (1.0 - 1e-4) * self.burnout_depth)
        length = np.stack([g.length(x) for g in self.grains])
        mass = np.stack([g.section.area(x) for g in self.grains]) * length * self.density
        polar = np.stack([g.section.polar_moment(x) for g in self.grains]) * length * self.density
        centre = self.centres[:, None] + np.stack([g.centre_shift(x) for g in self.grains])
        total = mass.sum(0)
        cg = (mass * centre).sum(0) / total
        transverse = 0.5 * polar + mass * (length**2 / 12.0 + (centre - cg) ** 2)
        return cg, np.stack([transverse.sum(0), polar.sum(0)], axis=1) / total[:, None]


def simulate_grain_motor(spec: GrainMotor) -> tuple[MotorData, BallisticsResult]:
    """Fire a motor on a sea-level test stand.

    Sections without rotational symmetry (moon burner, C-slot) are treated as if their centroid
    stayed on the axis: ``prop_inertia`` is the mean over both transverse axes.
    """
    prop, stack = spec.propellant, _Stack(spec)
    throat_diameter = spec.nozzle.throat_diameter
    if throat_diameter >= stack.bore:
        raise ValueError(f"motor {spec.name!r}: the throat is as wide as the grain; check throat_diameter")
    c_star = characteristic_velocity(prop.combustion_temperature, prop.molar_mass, prop.gamma)
    nozzle = Nozzle(
        0.25 * math.pi * throat_diameter**2, 0.25 * math.pi * spec.nozzle.exit_diameter**2, prop.gamma, c_star,
        math.radians(spec.nozzle.divergence_deg),
        throat_length_efficiency(spec.nozzle.efficiency, spec.nozzle.throat_length, throat_diameter),
    )
    x, t, p = _burn(prop, stack, nozzle)
    if not p.max() < 1e8:
        raise ValueError(f"motor {spec.name!r}: chamber pressure exceeds 100 MPa; check burn_rate_coeff (SI: m/s per Pa^n) and throat_diameter")
    if p.max() < 2.0 * P_SL:
        raise ValueError(f"motor {spec.name!r}: the chamber never builds up pressure; reduce throat_diameter or expose more propellant")
    thrust = nozzle.thrust(p, P_SL)
    end = np.flatnonzero(thrust > _BURNOUT_THRUST * thrust.max())[-1] + 1
    keep = _thin(t[: end + 1], p[: end + 1])
    x, t, p, thrust = x[keep], t[keep], p[keep], thrust[keep]
    thrust[-1] = 0.0

    flow = nozzle.mass_flow(p, P_SL) * (thrust > 0)
    flow, mass = consume(t, flow, prop.density * float(stack.volume(0.0)))
    cg, gyration = stack.mass_distribution(x)
    area = stack.burning_area(x)
    motor = MotorData(
        designation=spec.name, manufacturer="", time=t, thrust=thrust, mass_flow=flow, prop_mass=mass, prop_cg=cg,
        prop_inertia=gyration * mass[:, None], case_mass=spec.case_mass,
        case_cg=0.5 * spec.case_length if spec.case_cg is None else spec.case_cg,
        case_inertia=tube_inertia(spec.case_mass, spec.case_length, spec.case_diameter, stack.bore) if spec.case_inertia is None else np.array(spec.case_inertia, float),
        diameter=spec.case_diameter, length=spec.case_length, exit_diameter=spec.nozzle.exit_diameter,
        chamber_pressure=p, source="internal ballistics",
    )
    ports = [g.envelope_area - float(g.section.area(0.0)) for g in stack.grains]
    result = BallisticsResult(
        time=t, burned_depth=x, pressure=p, burning_area=area, kn=area / nozzle.throat_area,
        exit_pressure=nozzle.exit_pressure(p, P_SL), characteristic_velocity=c_star,
        expansion_ratio=nozzle.exit_area / nozzle.throat_area,
        port_to_throat=min((a / nozzle.throat_area for a in ports if a > 0), default=math.inf),
        volume_loading=float(stack.volume(0.0)) / stack.envelope,
    )
    return motor, result


def _burn(prop: PropellantSpec, stack: _Stack, nozzle: Nozzle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Burned depth, time and chamber pressure from ignition at ambient pressure to ambient again."""
    gas = GAS_CONSTANT / prop.molar_mass * prop.combustion_temperature  # R T, J/kg
    # Free volume: ports, burned propellant and the converging part of the nozzle (a 45 degree
    # cone), which keeps it positive for a grain that fills the case.
    d0, d1 = stack.bore, 2.0 * math.sqrt(nozzle.throat_area / math.pi)
    cone = math.pi / 24.0 * (d0 - d1) * (d0**2 + d0 * d1 + d1**2)

    def free_volume(x):
        return stack.envelope + cone - stack.volume(x)

    # Depth is a better independent variable than time: burnout is then the end of the interval.
    end = stack.burnout_depth
    still_burning = np.nextafter(end, 0.0)

    def rates(x, y):
        p = max(y[1], P_SL)
        burn_rate = prop.burn_rate_coeff * p**prop.burn_rate_exponent
        area = stack.burning_area(min(x, still_burning))
        dp = (gas * (prop.density * area - nozzle.mass_flow(p, P_SL) / burn_rate) - p * area) / free_volume(x)
        return [1.0 / burn_rate, dp]

    burn = solve_ivp(rates, (0.0, end), [0.0, P_SL], method="LSODA", max_step=end / 100.0, rtol=1e-6, atol=[1e-9, 1.0])
    if not burn.success:
        raise ValueError(f"the ballistics did not converge: {burn.message}")
    x, t, p = burn.t, burn.y[0], np.maximum(burn.y[1], P_SL)

    # Tail-off: the gas left at burnout escapes, dp/dt = -R T mdot(p) / V.
    if p[-1] > 1.1 * P_SL:
        falling = np.geomspace(p[-1], 1.01 * P_SL, 60)
        tail = cumulative_trapezoid(-free_volume(end) / (gas * nozzle.mass_flow(falling, P_SL)), falling, initial=0.0)
        x, t, p = np.append(x, np.full(59, end)), np.append(t, t[-1] + tail[1:]), np.append(p, falling[1:])
    return x, t, p


def _thin(t: np.ndarray, p: np.ndarray, steps: int = 200) -> np.ndarray:
    """Indices of samples spaced evenly along the pressure curve; the solver takes many more."""
    along = np.cumsum(np.abs(np.diff(t, prepend=t[0])) / t[-1] + np.abs(np.diff(p, prepend=p[0])) / p.max())
    first_in_step = np.unique(np.floor(along * steps), return_index=True)[1]
    return np.union1d(first_in_step, len(t) - 1)
