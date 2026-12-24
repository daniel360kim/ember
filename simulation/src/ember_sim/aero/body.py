r"""Normal force of the body, prepared for the run-time model.

Two mechanisms, after Allen and Perkins (NACA Report 1048, 1951) and Jorgensen (NASA TR R-474,
1977):

* attached flow turns the cross-flow around the changing cross-section. Potential flow
  (``axisymmetric``) gives the load below Mach 1 and second-order shock-expansion theory above
  Mach 1.3. It is linear in the cross-flow, so its sum and its moment per Mach number carry
  it, whatever the number of strips;
* separated cross-flow drags each strip like a cylinder in the wind. It is quadratic in the
  local cross-flow and is summed over strips at run time. While the boundary layer is laminar it first has to
  build up, as the wake of a cylinder set in motion does: on its way to the station x a slice of air has
  moved across the body by x tan(alpha).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..geometry.model import VehicleGeometry
from . import axisymmetric, shock_expansion

#: Mach numbers at which the shock-expansion march is run.
SUPERSONIC_NODES = (1.3, 1.4, 1.5, 1.65, 1.85, 2.1, 2.5, 3.0, 3.7, 5.0)

#: Share of potential flow's negative lift that a closing body really develops. Three quarters
#: reproduces the fins-off pitching moments of the two Arcas Robin tunnel models at Mach 0.6 and
#: 0.8 (15 deg boattail, NASA TN D-4013, second-hand) within 2 percent; no other was available.
_CLOSING = 0.75

# Circular cylinder in cross-flow against cross-flow Mach number, laminar separation, and the
# finite-length factor for fineness 10 to 12, from Jorgensen, NASA TR R-474, Figs. 1 and 6; the
# factor against fineness from Fig. 4. Read from the figures by the HPR Sim project (MIT or
# Apache-2.0, github.com/nrdptel/fusionspace-eridanus), not by the author of this file.
_MN = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0, 2.8, 4.0, 4.8])
_CYLINDER = np.array([1.20, 1.20, 1.21, 1.27, 1.33, 1.46, 1.55, 1.52, 1.56, 1.99, 1.79, 1.68, 1.56, 1.49, 1.40, 1.34, 1.29, 1.27])
_ENDS = np.array([0.69, 0.70, 0.71, 0.717, 0.804, 0.815, 0.845, 0.994, 0.979, 0.769, 0.910, 0.937, 0.985, 0.984, 0.984, 0.984, 0.984, 0.984])
_FINENESS = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0])
_ENDS_AT_REST = np.array([0.577, 0.607, 0.643, 0.668, 0.685, 0.701, 0.724, 0.753, 0.775, 0.795, 0.815])

#: Cross-flow drag of a body whose boundary layer separates turbulent, over the laminar value.
#: Body-alone tests at Mach 0.3 to 0.6 and Re_d above 2e5 need 0.25 to 0.6 on the planform
#: area where laminar tests need 0.85 to 1.0 (NASA TM X-3128, AEDC-TR-75-125, NASA TN D-1297,
#: compared second-hand); 0.62 is the middle of that, and halves the error against the Arcas
#: Robin body at Mach 1.5 to 4.6, which was not used to choose it.
TURBULENT_CROSSFLOW = 0.62
#: Diameter Reynolds numbers between which that change happens. Tunnels differ: between 1.3 and 2.3e5 in one, 2.2 and
#: 4.3e5 in another, below 1.6e5 in an open jet (second-hand).
CROSSFLOW_TRANSITION = (1.5e5, 3.5e5)
#: Diameters by which air has moved across a body when half of the laminar cross-flow drag is there, and that drag over
#: the one of a cylinder that sheds vortices. The first is fitted to the body B3 of AEDC-TR-75-125 (fineness 10, Mach
#: 0.59, 9 to 20 deg, diameter Reynolds numbers 1.0 and 1.3e5), whose normal force it gives within 7 percent rms instead
#: of 24; NASA TN D-1297 puts the onset between 1.0 and 1.7. The second was measured between 2 and 5 diameters on
#: cylinders set in motion (T. Sarpkaya, NPS-69SL-78-008). All second-hand.
_ONSET, _FRESH_WAKE = 1.5, 1.2


@dataclass
class Profile:
    """Outer radius against distance from the nose tip, as conical elements."""

    x: np.ndarray            # (P,) m, non-decreasing; repeated where the radius steps
    r: np.ndarray            # (P,) m
    length: float
    diameter: float


@dataclass
class BodyAero:
    """Body loads on the Mach grid. Stations are body z, measured from the aft end."""

    profile: Profile
    load: np.ndarray          # (M, 2) m^2, m^3: slope of the attached normal force and its moment about z = 0
    load_reversed: np.ndarray  # (2,) the same in tail-first flight
    strip_area: np.ndarray    # (N,) m^2, planform
    strip_z: np.ndarray       # (N,) m
    strip_tilt: np.ndarray    # (N,) shifts turbulent cross-flow drag toward the downstream end
    onset: float              # m, air has moved so far across the body when half of the laminar cross-flow drag is there
    crossflow_mach: np.ndarray  # abscissa of ``crossflow``
    crossflow: np.ndarray     # (C, 4), see ``crossflow_table``
    supersonic: dict[float, shock_expansion.SupersonicBody]


def _simplify(x: np.ndarray, r: np.ndarray, elements: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample a curved piece with elements that share its turning and its length equally."""
    chord = r[0] + (r[-1] - r[0]) * (x - x[0]) / max(x[-1] - x[0], 1e-12)
    if np.max(np.abs(r - chord)) < 1e-3 * max(r.max(), 1e-9):
        return x[[0, -1]], r[[0, -1]]
    if len(x) <= elements + 1:
        return x, r
    angle = np.arctan2(np.diff(r), np.diff(x))
    mid = 0.5 * (x[1:] + x[:-1])
    turning = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(angle)))])
    turning = np.interp(x, mid, turning / max(turning[-1], 1e-9))
    measure = turning + (x - x[0]) / (x[-1] - x[0])
    xs = np.interp(np.linspace(measure[0], measure[-1], elements + 1), measure, x)
    return xs, np.interp(xs, x, r)


def body_profile(g: VehicleGeometry, elements: int = 20) -> Profile:
    """Conical-element profile of the whole body, nose tip first."""
    xs, rs = [], []
    for seg in sorted(g.segments, key=lambda s: -float(s.z[-1])):
        x, r = _simplify(g.length - np.asarray(seg.z, float)[::-1], np.asarray(seg.r, float)[::-1], elements)
        xs.append(x)
        rs.append(r)
    x, r = np.concatenate(xs), np.concatenate(rs)
    keep = np.concatenate([[True], (np.abs(np.diff(x)) > 1e-7) | (np.abs(np.diff(r)) > 1e-7)])
    x, r = np.maximum.accumulate(np.maximum(x[keep], 0.0)), np.maximum(r[keep], 0.0)
    if r.max() <= 0:
        raise ValueError("the body has zero radius everywhere; check the geometry")
    return Profile(x, r, float(g.length), float(2.0 * r.max()))


def crossflow_table(fineness: float) -> np.ndarray:
    """Cross-flow drag coefficient on the planform area at ``_MN``.

    Columns: with turbulent separation; with laminar separation across the wind; what small incidence
    adds to that, times the square of the cosine; the weight of laminar separation while the Reynolds number is low.

    Jorgensen's finite-length factor was measured on bodies of fineness near 11. For others it
    is rescaled by its known variation at rest, an effect that dies out as the factor rises
    to 1 with cross-flow Mach number. It stands for air that flows around the ends, which it does across
    the wind and not along it. Laminar and turbulent separation differ only while the cross-flow
    is subcritical, so both merge between cross-flow Mach 0.3 and 0.6.
    """
    rest = np.interp(fineness, _FINENESS, _ENDS_AT_REST)
    risen = np.maximum.accumulate((_ENDS - _ENDS[0]) / (1.0 - _ENDS[0]))
    ends = _ENDS * (rest + (1.0 - rest) * risen) / (_ENDS[0] + (1.0 - _ENDS[0]) * risen)
    slow = np.clip((0.6 - _MN) / 0.3, 0.0, 1.0)
    return np.stack([_CYLINDER * ends * (1.0 - (1.0 - TURBULENT_CROSSFLOW) * slow), _CYLINDER * ends, _CYLINDER * (_FRESH_WAKE - ends), slow], axis=1)


def _slices(p: Profile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edges aft of the tip, radius there, and body z at the middle of 1500 equal slices."""
    x = np.linspace(0.0, p.length, 1501)
    return x, np.interp(x, p.x, p.r), p.length - 0.5 * (x[1:] + x[:-1])


def _developed(step: np.ndarray) -> np.ndarray:
    """Changes of cross-section area with the closing ones at the strength they really develop."""
    return np.where(step < 0, _CLOSING * step, step)


def _attached_load(p: Profile, viscous: bool = True) -> np.ndarray:
    """Attached load below Mach 1, nose first, from potential flow.

    With ``viscous`` the outer flow sees a body widened by the boundary layer and closing less than
    it does. The displacement thickness is that of a turbulent flat plate, 0.046 x Re_x^-0.2, at
    60 m/s at sea level. It adds 5 percent of lift to a body 6 diameters long and 18 percent at 24,
    and varies only as Re^-0.2. Mach number is left out: linear theory moves the centre of pressure
    forward as Mach 1 nears, ogive-cylinders in tunnels show it moving slightly aft.
    """
    x, r = np.append(p.x[0], p.x), np.append(0.0, p.r)  # a flat front is a face to panel, too
    x, r = axisymmetric.panels(x, r, p.diameter)
    if viscous:
        r = r + 0.046 * 4.1e6**-0.2 * x**0.8
        r = np.sqrt(np.append(0.0, np.cumsum(_developed(np.diff(r**2)))))
    return axisymmetric.normal_force(x, r)


def _reversed_load(p: Profile) -> np.ndarray:
    """The same tail first, from slender-body theory: load 2 dS, with the base as the front face."""
    x, r, z = _slices(p)
    load = 2.0 * _developed(-np.diff(np.pi * r**2))
    return np.array([load.sum() + 2.0 * np.pi * p.r[-1] ** 2, load @ z])


def _over_mach(p: Profile, slow: np.ndarray, solved: dict[float, shock_expansion.SupersonicBody], machs: np.ndarray) -> np.ndarray:
    """(M, 2): the attached load ``slow`` up to Mach 1, joined to the shock-expansion solutions."""
    nodes = [0.0, 1.0, *solved]
    values = [slow, slow, *([s.slope_area, p.length * s.slope_area - s.moment] for s in solved.values())]
    return PchipInterpolator(nodes, np.array(values), axis=0)(np.clip(machs, 0.0, nodes[-1]))


def inviscid(b: BodyAero, machs: np.ndarray) -> BodyAero:
    """The same body as a solver without viscosity sees it: no boundary layer and no separation."""
    load = _over_mach(b.profile, _attached_load(b.profile, viscous=False), b.supersonic, machs)
    return replace(b, load=load, crossflow=np.zeros_like(b.crossflow))


def body_aero(g: VehicleGeometry, machs: np.ndarray, strips: int) -> BodyAero:
    """Prepare the body's normal force."""
    p = body_profile(g)
    solved = {m: s for m in SUPERSONIC_NODES if (s := shock_expansion.solve(m, p.x, p.r)) is not None}

    x, r, z = _slices(p)
    dx, r_mid = np.diff(x), 0.5 * (r[1:] + r[:-1])
    plan = 2.0 * r_mid * dx
    strip = np.minimum((np.arange(len(dx)) * strips) // len(dx), strips - 1)
    area = np.bincount(strip, plan, strips)
    centre = np.bincount(strip, plan * z, strips) / np.maximum(area, 1e-12)
    # Turbulent separation develops along the body: at small incidence tests place the cross-flow force
    # near the tail, at 90 deg it is spread evenly. The tilt adds no net force.
    tilt = 1.0 - 2.0 * centre / p.length
    tilt = tilt - (area @ tilt) / area.sum()
    return BodyAero(
        profile=p, load=_over_mach(p, _attached_load(p), solved, machs), load_reversed=_reversed_load(p),
        strip_area=area, strip_z=centre, strip_tilt=tilt, onset=_ONSET * p.diameter,
        crossflow_mach=_MN, crossflow=crossflow_table(p.length / p.diameter), supersonic=solved,
    )
