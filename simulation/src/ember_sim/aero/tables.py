"""Everything the run-time model needs to know about a vehicle, as plain arrays."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .body import BodyAero
from .drag import DragPart
from .fins import FinAero

#: Quantities per fin in ``AeroTables.channels``, in the order ``AeroForces._fins`` unpacks them.
FIN_CHANNELS = 12


@dataclass
class AeroTables:
    """Lookup tables in SI units. ``F`` fins in all sets, ``R`` Reynolds nodes, ``M`` Mach nodes.

    ``channels`` holds, per Mach number and in this order, with widths ``channel_sizes``:

    * body (8): the 2 x 2 matrices that multiply ``|u|`` and ``u``, taking the lateral velocity
      ``[a, b]`` to ``[f, m]``;
    * drag areas that depend on Reynolds number (3R): friction, then the base, as half the sum
      and half the difference of its nose-first and tail-first values;
    * the other axial terms (5): what to add to the friction (nothing) and to the two halves of the
      base, which is the pressure drag area, then the off-axis moments of drag, ``sum(area y)``
      and ``-sum(area x)``;
    * fins (12F);
    * the small-angle centre of pressure (1).
    """

    mach: np.ndarray              # (M,) uniform from 0
    channels: np.ndarray          # (M, C)
    channel_sizes: list[int]
    log_re: np.ndarray            # (R,) uniform, log10 of Reynolds number per metre
    ref_area: float
    ref_diameter: float
    base_area: float              # m^2
    separation: tuple[float, float]  # log10 of Reynolds number per metre between which cross-flow separation turns turbulent
    strip_z: np.ndarray           # (N,)
    strip_area: np.ndarray        # (N,)
    strip_tilt: np.ndarray        # (N,)
    crossflow_step: float         # cross-flow Mach number per row of ``crossflow``
    crossflow: np.ndarray         # (C, 2) drag with turbulent separation, and what laminar separation adds
    fin_count: int = 0
    control_count: int = 0
    fin_normal: np.ndarray | None = None      # (2, F)
    fin_radial: np.ndarray | None = None      # (2, F)
    fin_radius: np.ndarray | None = None      # (F,)
    fin_centroid: np.ndarray | None = None    # (F,)
    fin_cant: np.ndarray | None = None        # (F,) sine
    mix_alike: np.ndarray | None = None       # (n, F)
    mix_differing: np.ndarray | None = None   # (n, F)
    brake_area: float | None = None           # m^2, drag area at full deployment
    cp_override: float | None = None
    # Kept for the static build-up shown in the Studio, not used at run time.
    body: BodyAero | None = None
    fin_sets: list[tuple[str, FinAero]] = field(default_factory=list)
    parts: list[DragPart] = field(default_factory=list)


def small_angle(tables: AeroTables) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Normal-force slope (m^2 per rad) and its first moment about z = 0 (m^3) at zero
    incidence, per component, on the Mach grid. A set of one or two fins is averaged over
    roll angle."""
    out = {"body": (tables.body.load[:, 0], tables.body.load[:, 1])}
    for name, f in tables.fin_sets:
        lift = 0.5 * f.count * f.slope * f.upwash
        slope, moment = out.get(name, (0.0, 0.0))  # sets may share a name
        out[name] = (slope + lift * (1.0 + f.carry), moment + lift * (f.z_ac + f.carry * f.z_carry))
    return out
