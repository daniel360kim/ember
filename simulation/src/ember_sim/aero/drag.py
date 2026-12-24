r"""Axial-force build-up, part by part, as drag areas on a (Mach, Reynolds) grid.

Every part contributes a drag area ``D / q`` for flow along the axis, nose first and tail
first. The run-time model scales friction with ``V u`` and pressure with ``u |u|``, where ``u``
is the axial component of the airspeed, which carries them to any angle of attack: wall shear
follows the total velocity, pressure forces the axial one (Jorgensen, NASA TR R-474, uses the
same cos^2 law).

Page numbers of Hoerner's *Fluid-Dynamic Drag* (1965) and all values marked "second-hand" were
taken from the literature notes of the HPR Sim project (github.com/nrdptel/fusionspace-eridanus,
MIT or Apache-2.0); the originals could not be opened when this was written.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.model import DragItem, FinGeometry, VehicleGeometry
from .body import Profile
from .fins import mean_chord, outline_area
from .flow import smoothstep, stagnation_cp
from .shock_expansion import SupersonicBody

#: Flat base behind a cylinder with a turbulent boundary layer 0.13 diameters thick, base drag
#: on the base area. Below Mach 1.3 the mean of tests without a rear sting (NASA TP-2638, tabulated
#: at Mach 0.30 to 0.82; Hart's and Peck's free flights and Cubbage's tunnel to 1.25), above it the
#: base term of MIL-HDBK-762's Table 5-4; second-hand. The usual 0.12 + 0.13 M^2 is lower below
#: Mach 0.5 and 15 to 45 percent higher from 0.7 to 1.0.
_BASE = (
    (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.6, 2.0, 2.4, 2.8, 3.2, 4.0, 5.0),
    (0.148, 0.153, 0.157, 0.160, 0.165, 0.172, 0.187, 0.225, 0.238, 0.228, 0.212, 0.203, 0.170, 0.147, 0.124, 0.106, 0.089, 0.063, 0.042),
)
#: Blunt trailing edge of a thin two-dimensional section, same definition (NACA TN 3548 and
#: Chapman, Wimbrow and Kester's wings above Mach 1.1; second-hand).
_EDGE_BASE = ((0.95, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0), (0.45, 0.50, 0.50, 0.45, 0.365, 0.30, 0.22, 0.16, 0.12, 0.07, 0.045))

# Wave drag of a nose through Mach 1 over its value at Mach 1.5: means of Stoney's flight models
# of fineness 3 (NASA TR R-100, Fig. 12, read second-hand). A nose that meets the body at an
# angle overshoots; one that blends in does not.
_RISE_MACH = (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5)
_RISE_SMOOTH = (0.0, 0.0, 0.0, 0.05, 0.28, 0.68, 0.83, 0.90, 0.93, 0.97, 0.99, 1.0)
_RISE_CORNER = (0.0, 0.05, 0.20, 0.50, 0.93, 1.24, 1.39, 1.32, 1.21, 1.10, 1.04, 1.0)
# Boattail drag through Mach 1 over its value at Mach 1.3, second-hand. The first from cones of 3 to 10 deg
# by Compton (NASA TN D-6789) and Cubbage (NACA RM L57B21), used up to 12 deg. Steeper ones peak lower:
# mean of seven cones of 15 and 16 deg by Compton and Runckel (NASA TM X-1960), Harrington (TM X-1785)
# and Cubbage, used from 16 deg.
_TAIL_MACH = (0.6, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3)
_TAIL_RISE = (0.0, 0.5, 0.8, 1.15, 1.4, 1.4, 1.22, 1.12, 1.0)
_STEEP_TAIL_RISE = (0.32, 0.49, 0.74, 0.94, 1.08, 1.10, 1.10, 1.04, 1.0)
#: Mean length of those cones in body diameters.
_STEEP_TAIL_LENGTH = 0.65
#: Largest mean suction on them at Mach 1.3. A cone of 20 deg stays below it, theory does not.
_MOST_TAIL_SUCTION = 0.35


#: Reynolds number per metre at 60 m/s and sea level, for effects too small to deserve a table.
_TYPICAL_REYNOLDS = 4.1e6

#: Reynolds number of the distance from the tip at which the boundary layer of a smooth nose turns turbulent. On a slender
#: cone flown below Mach 0.8 it was 2.7 to 4.2 million (NASA TP-1971), on two bodies in a quiet tunnel 3.0 to 4.3 million
#: (NACA RM A56G17); second-hand.
_TRANSITION = 3e6
#: Speed of flight times grain of the surface over viscosity: below the first, paint leaves a laminar layer alone; above the
#: second it has tripped it at the tip. In between the air at the top of the grain, a few centimetres behind the tip, passes
#: the 250 to 600 at which grains do so (NACA TN 4363, NACA TR 1349; second-hand).
_TRIPPING_GRAIN = (400.0, 1000.0)


@dataclass
class DragPart:
    """One line of the build-up. Areas have shape (M, R) for friction and base, (M, 1) for pressure."""

    name: str
    kind: str                # "friction" | "pressure" | "base"
    forward: np.ndarray      # m^2, nose-first flow
    reverse: np.ndarray      # m^2, tail-first flow
    lateral: tuple[float, float] = (0.0, 0.0)  # m, where the force acts
    spin_radius: float = 0.0  # m, lever arm of friction against a spin; 0 for fins, whose lift does far more


def skin_friction(reynolds, mach, roughness: float = 0.0) -> np.ndarray:
    """Mean skin-friction coefficient of a flat plate with an insulated wall, turbulent from its front edge.

    Args:
        reynolds: on the plate length.
        roughness: equivalent sand grain over the plate length.
    """
    re, m = np.maximum(np.asarray(reynolds, float), 10.0), np.asarray(mach, float)
    return np.maximum(_turbulent(re, m, roughness), laminar_friction(re))  # below Re of about 1e4 the flow is laminar anyway


def laminar_friction(reynolds) -> np.ndarray:
    """The same for a laminar layer (Blasius)."""
    return 1.328 / np.sqrt(np.maximum(np.asarray(reynolds, float), 10.0))


def _turbulent(reynolds: np.ndarray, mach: np.ndarray, roughness: float) -> np.ndarray:
    """Turbulent friction averaged over the plate, smooth to fully rough.

    Smooth: Karman and Schoenherr, 0.242 / sqrt(cf) = log10(Re cf), an integrated law of the
    wall, with Hoerner's compressibility ratio (1 + 0.15 M^2)^-0.58.

    Rough: the grains shift the logarithmic velocity profile by dB(k+), not at all below
    k+ = 2.25, fully above 90, and by Cebeci and Bradshaw's sine fit to sand-grain data between
    (*Momentum Transfer in Boundary Layers*, 1977). The constant 4.5 in dB makes the average agree
    within 8 percent with a numerical integration of the momentum equation along the plate, with
    Coles' law of the wake. Paint on a model rocket sits at k+ of 5 to 40. There the usual rule,
    the larger of the smooth and Schlichting's fully rough coefficient, reads 15 to 30 percent
    higher; fully rough it still is 17 percent higher.

    The shift keeps its form up to Mach 5 with k+ taken at the wall (Goddard, Caltech thesis,
    1957). Fully rough friction is the drag of the grains and falls with the density of the hot
    air around them, 1 / (1 + 0.178 M^2); that ratio is quoted from memory.
    """
    hot = 1.0 + 0.178 * mach * mach                     # wall over free-stream temperature
    at_wall = np.maximum(reynolds * hot**-1.76, 1e3)    # Reynolds number with the air at the wall
    cf = 0.455 / np.log10(at_wall) ** 2.58              # Prandtl and Schlichting, to start from
    law = np.sqrt(2.0) / 0.242
    for _ in range(10):
        k_plus = np.maximum(at_wall * roughness * np.sqrt(0.5 * cf), 1e-3)
        rough = np.sin(np.clip(0.4258 * (np.log(k_plus) - 0.811), 0.0, 0.5 * np.pi))
        shift = np.maximum(law * np.log10(k_plus) - 4.5, 0.0) * rough
        cf = 0.5 * cf + 1.0 / np.maximum(law * np.log10(at_wall * cf) - shift, 5.0) ** 2
    on_smooth = (1.0 + 0.15 * mach * mach) ** -0.58 * (np.log10(at_wall) / np.log10(np.maximum(reynolds, 1e3))) ** 2.58
    return cf * (on_smooth + (1.0 / hot - on_smooth) * rough)


def _table(mach, table) -> np.ndarray:
    return np.interp(mach, *table)


def _layer(x: float) -> float:
    """Turbulent boundary-layer thickness (m) at distance ``x`` (m) from the nose."""
    return 0.37 * x * (_TYPICAL_REYNOLDS * max(x, 1e-3)) ** -0.2


def _shade(height: float, x: float) -> float:
    """Wind speed that a step or a short shoulder of ``height`` m meets at distance ``x`` from the
    nose, over the free one: small ones sit in the slow air of the boundary layer (Hoerner p. 5-6)."""
    return min(1.0, 0.75 * (height / _layer(x)) ** (1.0 / 3.0))


_STEP = 9


def _regions(p: Profile) -> list[tuple[int, int, int]]:
    """Runs of alike elements as (kind, first point, last point).

    ``kind`` is 1 where the body widens toward the tail, -1 where it narrows, 0 on a cylinder and
    ``_STEP`` where the radius jumps.
    """
    dx, dr = np.diff(p.x), np.diff(p.r)
    sign = np.where(dx <= 0, _STEP, np.where(np.abs(dr) < 1e-4 * np.maximum(dx, 1e-12), 0, np.sign(dr))).astype(int)
    runs, i = [], 0
    while i < len(sign):
        j = i
        while j + 1 < len(sign) and sign[j + 1] == sign[i]:
            j += 1
        runs.append((int(sign[i]), i, j + 1))
        i = j + 1
    return runs


def _march_area(solved: dict[float, SupersonicBody], x0: float, x1: float, mach) -> np.ndarray | None:
    """Pressure drag area of a stretch of the body from the shock-expansion solutions, held
    constant below the slowest one. None if there is no solution."""
    if not solved:
        return None
    nodes = sorted(solved)
    values = []
    for m in nodes:
        s = solved[m]
        on = (s.x >= x0 - 1e-9) & (s.x <= x1 + 1e-9)
        values.append(float(s.cp[on] @ s.d_drag[on]))
    return np.interp(mach, nodes, values)


def nose_pressure(p: Profile, i: int, j: int, solved, mach: np.ndarray) -> np.ndarray:
    """Pressure drag area of a nose or flare between profile points ``i`` and ``j``.

    Subsonic: 0.8 sin^2 of the angle at which it meets the body, the flow separating there
    (Hoerner p. 3-12 with the Handbook of Supersonic Aerodynamics, as used by Niskanen 2009),
    or, for blunt rounded heads, a fall from the flat face's 0.8 to 0.01 for a hemisphere.
    From Mach 1.5 the shock-expansion march; in between Stoney's measured drag rise.
    """
    gained = np.pi * (p.r[j] ** 2 - p.r[i] ** 2)
    length, rise = p.x[j] - p.x[i], p.r[j] - p.r[i]
    end = np.arctan2(p.r[j] - p.r[j - 1], p.x[j] - p.x[j - 1])
    corner = float(np.clip(np.tan(end) * length / rise, 0.0, 1.0))
    fineness = length / (2.0 * rise)
    blunt = 0.8 * 0.0125 ** (np.log1p(fineness) / np.log(1.5))
    at_rest = max(0.8 * np.sin(end) ** 2, blunt)
    area = _march_area(solved, p.x[i], p.x[j], mach)
    if area is None:  # too blunt for an attached shock: modified Newtonian impact pressure
        slope = np.arctan2(np.diff(p.r[i : j + 1]), np.diff(p.x[i : j + 1]))
        rings = np.pi * np.diff(p.r[i : j + 1] ** 2)
        newton = float(np.sin(slope) ** 2 @ rings) / gained
        return gained * stagnation_cp(mach) * (at_rest + (max(newton, at_rest) - at_rest) * smoothstep(mach, 0.7, 1.4))
    reference = float(_march_area(solved, p.x[i], p.x[j], 1.5))
    growth = np.interp(mach, _RISE_MACH, _RISE_SMOOTH) * (1.0 - corner) + np.interp(mach, _RISE_MACH, _RISE_CORNER) * corner
    rising = gained * at_rest * stagnation_cp(np.minimum(mach, 1.0)) * np.maximum(1.0 - growth, 0.0) + reference * growth
    return np.where(mach >= 1.5, area, rising)


def boattail(p: Profile, i: int, j: int, solved, mach: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pressure drag area of a narrowing stretch and the relief it gives the base behind it.

    Measured suction on conical boattails of 3 to 16 deg at Mach 0.3 to 0.8 falls with their
    length but hardly depends on their angle: about the flat base's times exp(-l / 1.6 d). The
    base behind keeps the share 1 - c beta (l/d)^0.4 of its suction (beta in deg); c = 0.098 fits
    Compton's cones below Mach 0.8 (NASA TN D-4821), the rest Cortright and Schroeder (NACA RM
    E51F26), de Moraes and Nowitzky (NACA RM L54C16) and Kurzweg (in NACA TN 3819), second-hand.
    No base behind a cone steeper than 10 deg was available, so beta stops there.
    From about 16 deg the flow separates and both tend to base pressure.

    Through Mach 1 the drag of a steep cone falls with its length as it does at low speed. Seven cones
    of 15 and 16 deg then agree within 13 percent rms from Mach 0.6 to 1.3, and one of 20 deg, kept to
    check, within 9.
    """
    d1, lost = 2.0 * p.r[i], np.pi * (p.r[i] ** 2 - p.r[j] ** 2)
    length = p.x[j] - p.x[i]
    angle = np.degrees(np.arctan2(p.r[i] - p.r[j], length))
    apart = float(smoothstep(angle, 16.0, 30.0))
    base = _table(mach, _BASE)
    fall = 1.6 * d1
    slow = base * np.exp(-length / fall) * lost
    march = _march_area(solved, p.x[i], p.x[j], np.append(mach, 1.3))
    if march is None:
        attached = slow
    else:
        march = np.clip(march, 0.0, _MOST_TAIL_SUCTION * lost)
        fast, at_13 = march[:-1], march[-1]
        steep = np.clip((angle - 12.0) / 4.0, 0.0, 1.0)
        shorter = np.exp((_STEEP_TAIL_LENGTH * d1 - length) / fall) ** np.clip((1.3 - mach) / 0.1, 0.0, 1.0)
        through = (1.0 - steep) * np.interp(mach, _TAIL_MACH, _TAIL_RISE) + steep * shorter * np.interp(mach, _TAIL_MACH, _STEEP_TAIL_RISE)
        attached = np.where(mach >= 1.3, fast, np.maximum(slow, at_13 * through))
    coefficient = np.interp(mach, (0.8, 1.2, 1.75, 3.24), (0.098, 0.07, 0.053, 0.028))
    relief = np.clip(1.0 - coefficient * min(angle, 10.0) * (length / d1) ** 0.4, -0.15, 1.0)
    return (1.0 - apart) * attached + apart * base * lost, (1.0 - apart) * relief + apart


def laminar_run(p: Profile, roughness: float, reynolds: np.ndarray) -> np.ndarray:
    """Distance from the tip (m) over which the boundary layer stays laminar, by Reynolds number per metre.

    It ends at a Reynolds number, or sooner because the paint is rough, and at the latest where the nose does: at
    the joint with the tube. The usual step there, 0.1 to 0.3 mm, trips the layer above 45 to 130 m/s (limits of the
    X-21 programme, second-hand), and tubes carry seams, buttons and lugs. A smooth and closed one could stay
    laminar to its end below 30 m/s, with a quarter of the friction.

    So the drag coefficient of a painted rocket rises with speed: slow, its nose is laminar, and fast, the paint trips
    the layer. From the slow to the fast half of their coasts the drag of five recorded rockets rises 6 +- 2 percent more
    than with a layer that is turbulent from the tip, and 2 +- 2 percent more than with this one. No constant here
    was chosen for that.
    """
    kind, first, last = _regions(p)[0]
    if kind != 1 or p.r[first] > 0.05 * p.r[last]:      # no nose, or a blunt one
        return np.zeros_like(reynolds)
    smooth = 1.0 - smoothstep(np.log(reynolds * max(roughness, 1e-9)), *np.log(_TRIPPING_GRAIN))
    return np.minimum(_TRANSITION / reynolds, p.x[last]) * smooth


def body_friction(g: VehicleGeometry, p: Profile, mach: np.ndarray, reynolds: np.ndarray, laminar: float | None) -> list[DragPart]:
    """Friction of every body segment, each with its own roughness.

    Form factor: Hoerner's supervelocity term (p. 6-16) and DATCOM's transverse curvature. ``laminar`` is the share
    of the length ahead of transition, None to estimate it.
    """
    fineness = p.length / p.diameter
    form = 1.0 + 1.5 / fineness**1.5 + 0.0025 * fineness
    foremost = max(g.segments, key=lambda s: float(s.z[-1]))
    run = np.maximum(laminar_run(p, foremost.roughness, reynolds) if laminar is None else np.full_like(reynolds, laminar * p.length), 1e-6)
    parts = []
    for seg in g.segments:
        z, r = np.asarray(seg.z, float), np.asarray(seg.r, float)
        middle = 0.5 * (r[1:] + r[:-1])
        wetted = 2.0 * np.pi * middle * np.diff(z)
        ahead = wetted.sum() - np.interp(p.length - run, z, np.concatenate([[0.0], np.cumsum(wetted)]))
        saved = skin_friction(reynolds * run, mach[:, None], seg.roughness / run) - laminar_friction(reynolds * run)
        area = form * (wetted.sum() * skin_friction(reynolds * p.length, mach[:, None], seg.roughness / p.length) - ahead * saved)
        parts.append(DragPart(seg.name, "friction", area, area, spin_radius=float(np.sqrt(wetted @ middle**2 / wetted.sum()))))
    return parts


def body_pressure(g: VehicleGeometry, p: Profile, solved, mach: np.ndarray) -> tuple[list[DragPart], np.ndarray]:
    """Pressure drag of all sloping and stepped parts, and the share of its suction the base keeps."""
    cp0, base = stagnation_cp(mach), _table(mach, _BASE)
    parts: list[DragPart] = []

    def add(name: str, forward: np.ndarray, reverse: np.ndarray) -> None:
        parts.append(DragPart(name, "pressure", forward[:, None], reverse[:, None]))

    face = np.pi * p.r[0] ** 2
    if face > 1e-9:
        add("blunt front", face * cp0 * (0.8 + 0.1 * smoothstep(mach, 0.8, 1.2)), face * base)
    relief = np.ones_like(mach)
    for kind, i, j in _regions(p):
        area = np.pi * abs(p.r[j] ** 2 - p.r[i] ** 2)
        length = p.x[j] - p.x[i]
        name = _segment_name(g, p.length - 0.5 * (p.x[i] + p.x[j]))
        if kind == 1:
            shade = _shade(p.r[j] - p.r[i], p.x[i]) if i > 0 else 1.0
            add(name, shade**2 * nose_pressure(p, i, j, solved, mach), area * base * np.exp(-length / (3.2 * p.r[j])))
        elif kind == -1:
            forward, keeps = boattail(p, i, j, solved, mach)
            slope = np.arctan2(p.r[i] - p.r[j], length)
            add(name, forward, area * 0.8 * np.sin(slope) ** 2 * cp0)
            if p.length - p.x[j] < 0.25 * p.diameter:
                relief = keeps
        elif kind == _STEP and area > 0:
            shade = _shade(abs(p.r[j] - p.r[i]), p.x[i])
            facing, lee = 0.8 * shade**2 * cp0 * area, 0.2 * shade * area * base / base[0]
            widens = p.r[j] > p.r[i]
            add("radius step", facing if widens else lee, lee if widens else facing)
    return parts, relief


def body_base(p: Profile, relief: np.ndarray, mach: np.ndarray, reynolds: np.ndarray) -> tuple[list[DragPart], float]:
    """Suction on the flat base, and its area (m^2).

    A thick boundary layer fills the base: -0.22 in base drag per unit delta/d in Mariotti's
    tests, second-hand. Applied over the tested range of 0.11 to 0.17 only, and below Mach 1.
    """
    area = float(np.pi * p.r[-1] ** 2)
    if area < 1e-9:
        return [], 0.0
    thickness = 0.37 * p.length / p.diameter * np.maximum(reynolds * p.length, 1e4) ** -0.2
    filling = 1.42 * (np.clip(thickness, 0.11, 0.17) - 0.13)
    subsonic = 1.0 - smoothstep(mach, 0.9, 1.1)
    forward = (area * _table(mach, _BASE) * relief)[:, None] * (1.0 - subsonic[:, None] * filling)
    reverse = np.broadcast_to((area * 0.8 * stagnation_cp(mach))[:, None], forward.shape)
    return [DragPart("base", "base", forward, reverse)], area


def _segment_name(g: VehicleGeometry, z: float) -> str:
    for s in g.segments:
        if s.z[0] - 1e-9 <= z <= s.z[-1] + 1e-9:
            return s.name
    return "body"


def fin_parts(fin: FinGeometry, mach: np.ndarray, reynolds: np.ndarray) -> list[DragPart]:
    """Friction, and edge or thickness drag, of a fin set."""
    chord, _ = mean_chord(fin.outline)
    area = fin.count * outline_area(fin.outline)[0]
    cf = skin_friction(reynolds[None, :] * chord, mach[:, None], fin.roughness / chord)
    friction = 2.0 * area * (1.0 + 2.0 * fin.thickness / chord) * cf
    edges = _edge_drag(fin, area, mach)[:, None]
    return [DragPart(fin.name, "friction", friction, friction), DragPart(fin.name, "pressure", edges, edges)]


def _edge_drag(fin: FinGeometry, area: float, mach: np.ndarray) -> np.ndarray:
    """Pressure drag area of a fin set with total planform ``area``, by its section.

    An edge feels only the flow normal to it, so a swept one reaches a given state at a higher Mach number,
    and its drag follows cos^2 of the sweep. Square leading edge: 0.4 of the stagnation pressure on a long plate,
    whose separation bubble returns part of the face pressure (Hoerner p. 3-12, Fig. 22), 0.94 above Mach 1.2
    (p. 18-14). Round: two thirds of the stagnation pressure from Mach 1.4, and it begins at Mach 0.5, where the
    flow around it turns supersonic: 0.2 at Mach 0.8, where a plate with a round nose had 0.1 to 0.4 (Tain and
    Cumpsty, Proc. IMechE C 214, 2000, reduced second-hand).

    Square trailing edge: Hoerner's 0.135 / C_fB^(1/3) with C_fB the friction on the base area (p. 3-21), then
    the measured supersonic base pressure; a rounded one is given half of it.
    """
    chord, cos_sweep = mean_chord(fin.outline)
    ratio = fin.thickness / chord
    frontal = fin.count * fin.thickness * float(np.max(fin.outline[:, 1]))
    if fin.section == "double_wedge":
        return area * thickness_wave_drag(ratio, 4.0, mach)
    if fin.section == "airfoil":  # never more than the round edge it is made of
        return np.minimum(area * thickness_wave_drag(ratio, 7.5, mach), frontal * (2.0 / 3.0) * stagnation_cp(mach))
    normal = mach * cos_sweep
    if fin.section == "square":
        leading, share = 0.4 + 0.54 * smoothstep(normal, 0.8, 1.2), 1.0
    else:
        leading, share = (2.0 / 3.0) * smoothstep(normal, 0.5, 1.4), 0.5
    typical = skin_friction(_TYPICAL_REYNOLDS * chord, 0.0, fin.roughness / chord)
    slow = 0.135 / np.cbrt(2.0 * typical / ratio) * (1.0 + 1.08 * mach**2)
    trailing = np.where(mach < 0.95, np.minimum(slow, _EDGE_BASE[1][0]), _table(mach, _EDGE_BASE))
    return frontal * (leading * stagnation_cp(normal) * cos_sweep**2 + share * trailing)


def thickness_wave_drag(ratio: float, shape: float, mach: np.ndarray) -> np.ndarray:
    """Wave drag of a thin symmetric section on its planform area.

    Ackeret's ``K (t/c)^2 / beta``: K is 4 for a double wedge; about 7.5 was measured for a
    round-nosed 9 percent section (Hoerner p. 17-15, second-hand). The transonic similarity
    rule caps it near Mach 1 at about 3.5 (t/c)^(5/3) for a double wedge.
    """
    sonic = 1.3 * ratio ** (2.0 / 3.0)
    start = 1.0 - ratio ** (2.0 / 3.0)
    return shape * ratio**2 / np.sqrt(np.maximum(mach**2 - 1.0, 0.0) + sonic) * smoothstep(mach, start, 1.0)


def item_part(item: DragItem, mach: np.ndarray) -> DragPart:
    """Launch lug, rail button or protuberance.

    A lug is a tube: blunt face pressure on what blocks the flow (the bore counts as blocked
    once the lug is longer than its diameter), plus friction inside and out. A button is a pin
    standing on a wall, 0.8 on its side view (Hoerner p. 5-8). Pressure follows the stagnation
    pressure.
    """
    cp0 = stagnation_cp(mach)
    if item.cd is not None:
        area = item.cd * item.frontal_area * cp0
    elif item.kind == "launch_lug":
        if item.outer_diameter <= 0:
            raise ValueError(f"launch lug {item.name!r} needs an outer diameter to estimate its drag")
        disc = np.pi * item.outer_diameter**2 / 4.0
        count = max(1, round(item.frontal_area / disc))
        open_bore = max(1.0 - item.length / item.outer_diameter, 0.0)
        blocked = disc - np.pi * item.inner_diameter**2 / 4.0 * open_bore
        wetted = np.pi * (item.outer_diameter + item.inner_diameter) * item.length
        area = count * (0.85 * blocked * cp0 + wetted * skin_friction(_TYPICAL_REYNOLDS * item.length, mach))
    else:
        area = 0.8 * item.frontal_area * cp0
    return DragPart(item.name, "pressure", area[:, None], area[:, None], tuple(item.lateral))


def drag_parts(g: VehicleGeometry, p: Profile, solved, mach: np.ndarray, reynolds: np.ndarray, laminar: float | None = None) -> tuple[list[DragPart], float]:
    """All parts of the vehicle, and the base area (m^2). ``reynolds`` is per metre, ``laminar`` as in ``body_friction``."""
    pressure, relief = body_pressure(g, p, solved, mach)
    base, base_area = body_base(p, relief, mach, reynolds)
    parts = body_friction(g, p, mach, reynolds, laminar) + pressure + base
    for fin in g.fins:
        parts += fin_parts(fin, mach, reynolds)
    parts += [item_part(item, mach) for item in g.drag_items]
    return parts, base_area
