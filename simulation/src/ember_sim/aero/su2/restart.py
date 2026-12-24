"""Starting one flow from the solution of another.

Velocities, pressure coefficients and turbulence of similar flows are similar when speeds are in units
of the free-stream speed, so a finished case is a far better start than the undisturbed stream. Density
and energy, which SU2 stores as well, follow from the Mach number.
"""

from __future__ import annotations

import numpy as np

from ...core.constants import GAMMA_AIR
from .case import FreeStream, Su2Case

_TURBULENCE = {"sst": ("Turb_Kin_Energy", "Omega"), "sa": ("Nu_Tilde",), "euler": ()}


def start_fields(solved: dict[str, np.ndarray], case: Su2Case) -> dict[str, np.ndarray]:
    """Variables for ``output.write_solution`` that start ``case`` from a solution on the same mesh.

    Raises ValueError unless both use the same turbulence model.
    """
    if any(name not in solved for name in _TURBULENCE[case.turbulence]):
        raise ValueError(f"the solution to start from was not computed with the turbulence model {case.turbulence!r}")
    axes = [a for a in "xyz" if a in solved]
    velocity = {a: solved[f"Velocity_{a}"] for a in axes}
    cp = solved["Pressure_Coefficient"]
    out = {a: solved[a] for a in axes}
    if case.incompressible:
        out |= {"Pressure": 0.5 * cp} | {f"Velocity_{a}": v for a, v in velocity.items()}
    else:
        air = FreeStream.of(case)
        square = sum(v * v for v in velocity.values())
        pressure = np.maximum(air.pressure + 0.5 * cp, 0.1 * air.pressure)
        temperature = np.maximum(1.0 + 0.5 * (GAMMA_AIR - 1.0) * case.mach**2 * (1.0 - square), 0.1)   # constant total enthalpy
        density = pressure / air.pressure / temperature
        out |= {"Density": density} | {f"Momentum_{a}": density * v for a, v in velocity.items()}
        out["Energy"] = pressure / (GAMMA_AIR - 1.0) + 0.5 * density * square
    return out | {name: solved[name] for name in _TURBULENCE[case.turbulence]}
