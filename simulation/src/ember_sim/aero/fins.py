r"""Aerodynamics of a fin set as functions of Mach number.

Each fin is one point load that sees its own flow. At small incidence its force is
``q * slope * alpha`` at the aerodynamic centre, from lifting-surface theory
(``lifting_surface``), raised by the upwash around the body and accompanied by a load carried
over onto the body (``interference``). At large incidence a vortex lift adds to it, then the
fin stalls and becomes a flat plate. The run-time model (``model``) combines these pieces; this
module only prepares them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..geometry.model import FinGeometry
from . import lifting_surface
from .flow import smoothstep, stagnation_cp
from .interference import cross_flow_factors, finite_span
from .lifting_surface import PanelLoad

_SUBSONIC = (0.0, 0.3, 0.5, 0.7, 0.8, 0.88, 0.94)
_SUPERSONIC = (1.07, 1.12, 1.2, 1.3, 1.45, 1.65, 1.9, 2.3, 3.0, 4.0, 5.0)

#: Vortex lift factor in ``C_N = K_p sin a cos a + K_v sin^2 a``. Polhamus's leading-edge
#: suction analogy gives 3.1 to 3.4 for deltas and Lamar's extension 2.9 for a rectangle of
#: aspect ratio 1 (NASA TN D-3767 and TR R-428, read second-hand). That is for sharp edges. A round one keeps part of
#: its suction: wings of aspect ratio 2 and 3 with round-nosed sections gained about half as much (NASA Memo 2-27-59A,
#: second-hand).
_VORTEX_LIFT = {"square": 2.9, "double_wedge": 2.9, "rounded": 1.45, "airfoil": 1.45}

#: Slope of wings with sharp sections (double wedge, biconvex; 6 to 9 percent thick) over that of twins with
#: round-nosed ones: mean of two pairs of delta wings (NACA RM L51F01) and one of rolling fins (RM L50B10),
#: second-hand. Pairs differ by up to 0.2. It nearly halves the excess of slope against the two Arcas Robin
#: models from Mach 0.6 to 0.95 (NASA TN D-4013), which were not used to choose it.
_SHARP_SECTION = ((0.75, 0.90, 0.95, 1.0, 1.1), (0.93, 0.85, 0.80, 0.95, 1.0))


@dataclass
class FinAero:
    """One fin set on the Mach grid. Arrays have one entry per Mach number.

    Stations are body z (positive toward the nose), radii are from the body axis.
    """

    count: int
    angles: np.ndarray       # (count,) rad, roll position of each fin
    cant: float              # rad
    radius: float            # m, of the aerodynamic centre
    z_centroid: float        # m, where separated loads act
    z_trailing: float        # m, trailing edge abeam of the centroid, where the wake leaves
    z_reversed: float        # m, aerodynamic centre in tail-first flight
    slope: np.ndarray        # m^2/rad, isolated fin
    z_ac: np.ndarray         # m
    upwash: np.ndarray       # multiplies the cross-flow velocity seen by the fin
    carry: np.ndarray        # body force over fin force
    z_carry: np.ndarray      # m
    cant_gain: np.ndarray    # multiplies cant and roll-control deflection
    pitch_gain: float        # multiplies pitch-control deflection
    roll_radius: np.ndarray  # m, spin rate times this is the normal velocity in roll
    vortex: np.ndarray       # m^2, vortex-lift area
    broadside: np.ndarray    # m^2, drag area flat to the flow
    stall: np.ndarray        # sine of the incidence at half stall
    controlled: bool         # steered by servos


def outline_area(outline: np.ndarray) -> tuple[float, np.ndarray]:
    """Area and centroid of a closed polygon."""
    p, q = np.asarray(outline, float), np.roll(outline, -1, axis=0)
    c = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    area = 0.5 * c.sum()
    if abs(area) < 1e-12:
        raise ValueError("fin outline has no area; check its points")
    return abs(float(area)), ((p + q) * c[:, None]).sum(0) / (6.0 * area)


def mean_chord(outline: np.ndarray, stations: int = 200) -> tuple[float, float]:
    """Mean aerodynamic chord and cosine of the mean leading-edge sweep."""
    s = float(outline[:, 1].max())
    y = s * (np.arange(stations) + 0.5) / stations
    le, te = lifting_surface.chord_line(outline, y)
    c = te - le
    sweep = np.gradient(le, y)
    return float((c**2).sum() / c.sum()), float(np.mean(1.0 / np.sqrt(1.0 + sweep**2)))


@lru_cache(maxsize=128)
def _panel_loads(points: tuple, axis: float, body_end: float) -> tuple[list[PanelLoad], list[tuple[float, float]], float]:
    """Fin loads at all of the solver's Mach numbers, lift carried over onto the body at the
    supersonic ones, and the aerodynamic centre in reversed flow."""
    o = np.array(points)
    fin = [lifting_surface.subsonic(o, m, axis) for m in _SUBSONIC] + [lifting_surface.supersonic(o, m, axis) for m in _SUPERSONIC]
    onto_body = [lifting_surface.carry_over(o, m, axis, body_end) if min(axis, body_end) > 0 else (0.0, 0.0) for m in _SUPERSONIC]
    aft = float(o[:, 0].max())
    mirrored = np.stack([aft - o[:, 0], o[:, 1]], axis=1)
    return fin, onto_body, aft - lifting_surface.subsonic(mirrored, 0.0, axis).x


def _lifting_line_centre(outline: np.ndarray, r: float) -> tuple[float, float]:
    """Centre of the load carried over onto the body at subsonic speed, aft of the root LE.

    Returns the slender limit, half the setback of the tip leading edge, and the
    high-aspect-ratio limit, a swept lifting line with elliptic loading and its image in the
    body. NACA Report 1307 joins the same two limits; the report was not at hand to compare with.
    """
    s = float(outline[:, 1].max())
    y = s * (np.arange(200) + 0.5) / 200
    le, te = lifting_surface.chord_line(outline, y)
    quarter = le + 0.25 * (te - le)
    weight = np.sqrt(1.0 - (y / s) ** 2) / (r + y) ** 2
    return 0.5 * max(float(le[-1]), 0.0), float((quarter * weight).sum() / weight.sum())


def stall_angle(aspect: float) -> float:
    """Incidence at which a thin fin has lost half of its attached lift, rad.

    Fitted to wings and plates of aspect ratio 0.5 to 3 at chord Reynolds numbers of 0.3 to 2.2
    million, whose lift peaks near 40, 23, 20 and 18 deg at aspect ratios 1, 1.5, 2 and 3 (NACA
    TM 798, NACA TR 431, NASA Memo 2-27-59A, NASA TM-2001-210652; peaks read second-hand).
    """
    return float(np.radians(min(45.0, 14.0 + 24.0 / aspect**1.6)))


def fin_aero(fin: FinGeometry, machs: np.ndarray, body_end: float, abreast: int | None = None, viscous: bool = True) -> FinAero:
    """Prepare one fin set.

    ``body_end`` is the distance from the root leading edge aft over which the body carries
    attached flow, which limits the lift the fins can hand over to it. ``abreast`` counts the fins
    that stand side by side at this station, for sets that share it with others. Without
    ``viscous`` the fins are flat plates in attached flow at every incidence.
    """
    o = np.asarray(fin.outline, float)
    s, r = float(o[:, 1].max()), max(float(fin.body_radius), 0.0)
    if s <= 0:
        raise ValueError(f"fin set {fin.name!r} has no span outside the body")
    area, centroid = outline_area(o)
    aspect = 2.0 * s * s / area
    le, te = lifting_surface.chord_line(o, np.array([0.0, centroid[1]]))
    root = float(te[0] - le[0])
    solved, onto_body, x_reversed = _panel_loads(tuple(map(tuple, np.round(o, 7))), round(r, 7), round(max(body_end, 0.0), 7))
    nodes = np.array(_SUBSONIC + _SUPERSONIC)
    slope = _over_mach(nodes, [p.area for p in solved], machs)

    # Neighbouring fins and the body change the flow each fin sees. At finite span they do so less;
    # above Mach 1 a neighbour is felt only on the part of the root behind its Mach line.
    tau, abreast = r / (r + s), abreast or fin.count
    pair, ring = cross_flow_factors(2, tau), cross_flow_factors(abreast, tau)
    beta = np.sqrt(np.abs(1.0 - machs**2))
    gap = 2.0 * np.pi * max(r, 1e-9) / abreast
    felt = np.clip(1.0 - gap * beta / max(root, 1e-9), 0.0, 1.0)

    def neighbours(factor: float) -> np.ndarray:
        return np.where(machs < 1.0, finite_span(factor, beta * aspect), 1.0 + (factor - 1.0) * felt)

    upwash = pair.upwash * neighbours(ring.upwash / pair.upwash)
    beside = float(np.clip(body_end / max(root, 1e-9), 0.0, 1.0))
    planar = np.array([(body / p.area, x) for (body, x), p in zip(onto_body, solved[len(_SUBSONIC):])])
    carry, x_body = _carry_over(o, r, aspect, machs, planar, beside * ring.body)
    radius = r + solved[0].y
    roll = _over_mach(nodes, [p.roll for p in solved], machs) * neighbours(ring.roll)

    # The leading-edge vortex vanishes as the leading edge turns supersonic. No stall data were at
    # hand above Mach 1, where thin wings keep gaining force to larger angles; 45 deg is assumed.
    supersonic = smoothstep(machs, 0.9, 1.4)
    stall = stall_angle(aspect)
    separated = 1.0 if viscous else 0.0
    sharp = np.interp(machs, *_SHARP_SECTION) if viscous and fin.section == "double_wedge" else 1.0
    # Flat plate broadside: 1.17 at rest (Hoerner, Fluid-Dynamic Drag, p. 3-16), split here into
    # a stagnation part and a wake part so that it follows the Mach number.
    front, rear = 0.75 * stagnation_cp(machs), np.where(machs < 1.0, 0.42 + 0.2 * machs**2, 0.62 / np.maximum(machs, 1.0))
    return FinAero(
        count=fin.count,
        angles=fin.rotation + 2.0 * np.pi * np.arange(fin.count) / fin.count,
        cant=fin.cant,
        radius=radius,
        z_centroid=float(fin.z_root_le - centroid[0]),
        z_trailing=float(fin.z_root_le - te[1]),
        z_reversed=float(fin.z_root_le - x_reversed),
        slope=slope * sharp,
        z_ac=fin.z_root_le - _aerodynamic_centre(nodes, [p.x for p in solved], machs),
        upwash=upwash,
        carry=carry / upwash,
        z_carry=fin.z_root_le - x_body,
        cant_gain=neighbours(ring.cant),
        pitch_gain=ring.deflection,
        roll_radius=roll / (slope * radius),
        vortex=separated * area * _VORTEX_LIFT[fin.section] * (1.0 - supersonic),
        broadside=separated * area * (front + rear),
        stall=np.sin(stall + (np.radians(45.0) - stall) * supersonic) if viscous else np.full(len(machs), 2.0),
        controlled=fin.control is not None,
    )


def _over_mach(nodes: np.ndarray, values, machs: np.ndarray) -> np.ndarray:
    """Monotone interpolation over Mach number, held beyond the ends."""
    return PchipInterpolator(nodes, values)(np.clip(machs, nodes[0], nodes[-1]))


def _aerodynamic_centre(nodes: np.ndarray, x, machs: np.ndarray) -> np.ndarray:
    """Centre of attached lift aft of the root leading edge.

    Linear theory moves it toward the leading edge as Mach 1 is approached. Tests do not show
    that (NACA TN 3671, second-hand): it stays put to about Mach 0.95 and reaches the
    supersonic value near Mach 1.2, so the solutions in between are skipped.
    """
    slow, fast = nodes <= 0.7, nodes >= 1.2
    x = np.asarray(x)
    held = x[slow][-1]
    return _over_mach(np.concatenate([nodes[slow], [0.95], nodes[fast]]), np.concatenate([x[slow], [held], x[fast]]), machs)


def _carry_over(o: np.ndarray, r: float, aspect: float, machs: np.ndarray, planar: np.ndarray,
                slender: float) -> tuple[np.ndarray, np.ndarray]:
    """Lift carried over onto the body, over that of the isolated fin, and its centre aft of
    the root leading edge.

    ``planar`` holds both at the supersonic nodes. ``slender`` is the slender-body factor K_B(W)
    times the share of the root chord that lies beside attached flow. It is used up to the
    Mach number where NACA Report 1307 (eq. 22) hands over to the planar supersonic model, which
    knows where the body ends. The two do not meet, so they are faired between Mach 1.1 and 0.1
    beyond the hand-over. Counting only the part ahead of dead air is what the planar model does too;
    with the full factor the slope of two Arcas Robin models, whose fins overlap a 15 deg
    boattail, read 20 to 25 percent high at Mach 1.2 instead of 9 to 14 (NASA TN D-4013). A vortex
    lattice with a flat body that ends there gives them 0.85 of the full load on fins and body, this
    rule 0.87.
    """
    slender_x, line_x = _lifting_line_centre(o, r)
    beta = np.sqrt(np.abs(1.0 - machs**2))
    x_slender = slender_x + (line_x - slender_x) * beta * aspect / (beta * aspect + 1.5)
    if r <= 0:
        return np.zeros_like(machs), x_slender
    y = np.array([0.02, 0.98]) * float(o[:, 1].max())
    le, te = lifting_surface.chord_line(o, y)
    taper = np.clip((te[1] - le[1]) / (te[0] - le[0]), 0.0, 1.0)
    tangent = (le[1] - le[0]) / (y[1] - y[0])
    switch = np.sqrt(1.0 + max(4.0 / (aspect * (1.0 + taper)) - tangent, 0.0) ** 2)
    nodes = np.array(_SUPERSONIC)
    factor, x_planar = _over_mach(nodes, planar, machs).T
    f = smoothstep(machs, 1.1, 1.1 + max(switch - 1.0, 0.1))
    moment = (1.0 - f) * slender * x_slender + f * factor * x_planar
    factor = (1.0 - f) * slender + f * factor
    return factor, np.where(factor > 1e-6, moment / np.maximum(factor, 1e-6), x_slender)
