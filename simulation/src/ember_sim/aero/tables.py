"""Everything the run-time model needs to know about a vehicle, as plain arrays."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .body import BodyAero
from .drag import DragPart
from .fins import FinAero

#: Quantities per fin in ``AeroTables.channels``, in the order ``AeroForces._fins`` unpacks them.
FIN_CHANNELS = 13


@dataclass
class AeroTables:
    """Lookup tables in SI units. ``F`` fins in all sets, ``R`` Reynolds nodes, ``M`` Mach nodes.

    ``channels`` holds, per Mach number and in this order, with widths ``channel_sizes``:

    * body (8): the 2 x 2 matrices that multiply ``|u|`` and ``u``, taking the lateral velocity
      ``[a, b]`` to ``[f, m]``;
    * what depends on the Reynolds number (4R): drag area of friction, then of the base, as half the
      sum and half the difference of its nose-first and tail-first values, then the friction of the
      body times the square of its radius (m^4), which damps roll;
    * the other axial terms (5): what to add to the friction (nothing) and to the two halves of the
      base, which is the pressure drag area, then the off-axis moments of drag, ``sum(area y)``
      and ``-sum(area x)``;
    * fins (13F);
    * wakes (F F, or none): what a unit normal velocity at a fin ahead (row) takes from the fins
      behind it (column) in attached flow;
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
    strip_reach: np.ndarray       # (2, N) distance of the strips from the tail and from the nose, over ``BodyAero.onset``
    crossflow_step: float         # cross-flow Mach number per row of ``crossflow``
    crossflow: np.ndarray         # (C, 4), the columns of ``body.crossflow_table``
    fin_count: int = 0
    control_count: int = 0
    fin_normal: np.ndarray | None = None      # (2, F)
    fin_radial: np.ndarray | None = None      # (2, F)
    fin_radius: np.ndarray | None = None      # (F,)
    fin_centroid: np.ndarray | None = None    # (F,)
    fin_cant: np.ndarray | None = None        # (F,) sine
    mix_alike: np.ndarray | None = None       # (n, F)
    mix_differing: np.ndarray | None = None   # (n, F)
    wash: np.ndarray | None = None            # (M, F, F), the wake columns; None if no fin stands behind another
    wake_reach: np.ndarray | None = None      # (F, F) square of the distance a wake has travelled, over half the span that shed it
    of_set: np.ndarray | None = None          # (S, F) one where the fin belongs to the set, else zero
    vortex_wash: np.ndarray | None = None     # (S, N) 1/m^2, ``interference.body_vortex_wash`` for strips ahead of the set, else zero
    vortex_age: np.ndarray | None = None      # (S, N) square of the distance from the strip to the set, over what lets a vortex drift away
    brake_area: float | None = None           # m^2, drag area at full deployment
    cp_override: float | None = None
    # Kept for the static build-up shown in the Studio, not used at run time.
    body: BodyAero | None = None
    fin_sets: list[tuple[str, FinAero]] = field(default_factory=list)
    parts: list[DragPart] = field(default_factory=list)


def small_angle(tables: AeroTables) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Normal-force slope (m^2 per rad) and its first moment about z = 0 (m^3) at zero
    incidence, per component, on the Mach grid. A set of one or two fins is averaged over
    roll angle. Fins behind others carry what the wakes of those leave them."""
    out = {"body": (tables.body.load[:, 0], tables.body.load[:, 1])}
    felt = _felt(tables)
    for name, f in tables.fin_sets:
        own, felt = np.split(felt, [f.count], axis=1)
        lift = 0.5 * f.slope * own.sum(axis=1)
        slope, moment = out.get(name, (0.0, 0.0))  # sets may share a name
        out[name] = (slope + lift * (1.0 + f.carry), moment + lift * (f.z_ac + f.carry * f.z_carry))
    return out


def _felt(t: AeroTables) -> np.ndarray:
    """(M, F): normal velocity at every fin over that of a lone fin, on average over roll angle."""
    upwash = np.concatenate([np.zeros((len(t.mach), 0)), *(np.repeat(f.upwash[:, None], f.count, axis=1) for _, f in t.fin_sets)], axis=1)
    if t.wash is None:
        return upwash
    return upwash + np.einsum("mj,mji,ji->mi", upwash, t.wash, t.fin_normal.T @ t.fin_normal)
