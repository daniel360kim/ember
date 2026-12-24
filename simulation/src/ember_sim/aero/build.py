"""Compiles a vehicle's external shape into the run-time aerodynamic model."""

from __future__ import annotations

import numpy as np
import torch

from ..geometry.model import FinGeometry, VehicleGeometry
from ..spec.vehicle import AeroOptions
from .body import CROSSFLOW_TRANSITION, BodyAero, Profile, body_aero, inviscid
from .coefficients import coefficients_at
from .correction import fit_correction
from .database import AeroDatabase
from .drag import DragPart, drag_parts
from .fins import FinAero, fin_aero
from .flow import smoothstep
from .interference import body_vortex_wash, wake_wash
from .model import AeroForces
from .tables import FIN_CHANNELS, AeroTables, small_angle

#: Mach grid of the lookup tables. Flight beyond the end uses the last values.
MACH = np.linspace(0.0, 5.0, 201)
#: log10 of the Reynolds number per metre: from 1 m/s in the thin air at 30 km to Mach 7 at sea level.
LOG_RE = np.linspace(3.0, 8.25, 36)
#: Taper of the body, deg, up to which the flow follows it, and from which it is gone.
_SEPARATION = (8.0, 12.0)
#: A wake that has drifted this many spans of the fin that shed it out of its plane takes half as
#: much from the fins behind. Fitted to the share of its lift that a rectangular fin set keeps in
#: line behind an equal one, 0.28, 0.47, 0.72 and 0.85 at 0, 4, 8 and 12 deg (C. E. Grigsby, NACA RM
#: L52H05, 1952, second-hand, for a gap taken as 4 body diameters).
_WAKE_DRIFT = 0.5
#: A vortex from the body has half of its effect left after the air has moved this many body diameters across the body. A
#: cylinder sheds one every 2.5 (Strouhal number 0.2) and a pair in 5; between 3 and 5 nothing else changes the results.
_VORTEX_DRIFT = 4.0


def build_aero(
    g: VehicleGeometry,
    options: AeroOptions | None = None,
    database: AeroDatabase | None = None,
    *,
    brake_area: float | None = None,
    check_geometry: bool = True,
) -> AeroForces:
    """Build the level-0 aerodynamic model of a vehicle.

    Args:
        g: external shape.
        options: strips, laminar fraction, the factor on the drag and the testing overrides. The file named by
            ``options.database`` is not opened here; load it and pass it as ``database``.
        database: samples from a higher-fidelity source, blended in as a correction.
        brake_area: drag area (cd times exposed area, m^2) of airbrakes at full deployment; the
            ``airbrake`` argument of ``loads`` scales it. Brakes open in opposed pairs, so they
            push along the axis and their station does not matter.
        check_geometry: refuse a database computed for another shape.
    """
    options = options or AeroOptions()
    if not g.segments:
        raise ValueError("the vehicle has no body to compute aerodynamics for")
    if database is not None:
        if check_geometry and not database.matches(g):
            raise ValueError(
                "the aerodynamic database was computed for a different external shape; recompute it, "
                "or pass check_geometry=False to use it anyway"
            )
        if options.cp_override is not None or options.cd_override is not None:
            raise ValueError("cp_override and cd_override contradict an aerodynamic database; remove one or the other")
    body = body_aero(g, MACH, options.strips)
    fins = _fin_sets(g, body.profile)
    parts, base_area = drag_parts(g, body.profile, body.supersonic, MACH, 10.0**LOG_RE, options.laminar_fraction)
    model = AeroForces(_tables(g, options, body, fins, parts, base_area, brake_area))
    if database is not None:
        attached = _inviscid_model(g, options, body)
        model.correction = fit_correction(database, lambda points: coefficients_at(model, points), lambda points: coefficients_at(attached, points),
                                          g.ref_area, g.ref_diameter)
        if model.correction is not None:
            model.by_mach.values[:, -1] = torch.as_tensor(_centre(model.tables, g.ref_area * model.correction.slopes(MACH)))
    model.drag_factor = options.drag_factor     # last, because a database corrects the drag as computed
    return model


def _inviscid_model(g: VehicleGeometry, options: AeroOptions, body: BodyAero) -> AeroForces:
    """Lateral loads as a solver without viscosity sees them: nothing separates, not even from a
    steep boat-tail, there is no boundary layer, and small parts have no drag to turn the rocket."""
    return AeroForces(_tables(g, options, inviscid(body, MACH), _fin_sets(g, body.profile, viscous=False), [], 0.0, None))


def _fin_sets(g: VehicleGeometry, p: Profile, viscous: bool = True) -> list[tuple[str, FinAero]]:
    rings = _rings(g.fins)
    abreast = [sum(f.count for f, r in zip(g.fins, rings) if r == ring) for ring in rings]
    return [(f.name, fin_aero(f, MACH, _attached_behind(p, f) if viscous else f.z_root_le, n, viscous)) for f, n in zip(g.fins, abreast)]


def _rings(fins: list[FinGeometry]) -> list[int]:
    """Which ring every set belongs to. Fins of similar size that stand side by side act on each
    other as one ring, whether they come as one set of three or as three sets of one."""
    rings = list(range(len(fins)))
    for i, a in enumerate(fins):
        for j, b in enumerate(fins[:i]):
            overlap = min(a.z_root_le, b.z_root_le) - max(a.z_root_le - a.root_chord, b.z_root_le - b.root_chord)
            if overlap > 0.5 * min(a.root_chord, b.root_chord) and 0.5 < a.span / b.span < 2.0:
                rings = [rings[j] if r == rings[i] else r for r in rings]
    return rings


def _attached_behind(p: Profile, fin: FinGeometry) -> float:
    """Length of body behind the fin's root leading edge that carries attached flow, m.

    The dead air behind a step or a steep boat-tail cannot take over lift from the fins. The slope is
    taken over a tenth of a diameter, so that the edge of a joint does not count.
    """
    x = np.linspace(p.length - fin.z_root_le, p.length, 400)
    half = 0.05 * p.diameter
    taper = np.degrees(np.arctan((np.interp(x - half, p.x, p.r) - np.interp(x + half, p.x, p.r)) / (2.0 * half)))
    attached = np.minimum.accumulate(1.0 - smoothstep(taper, *_SEPARATION))
    return float(np.trapezoid(attached, x))


def _halves(forward: np.ndarray, reverse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half the sum and half the difference: ``even |u| + odd u`` is the nose-first value for
    positive ``u`` and the tail-first one for negative ``u``."""
    return 0.5 * (forward + reverse), 0.5 * (forward - reverse)


def _tables(g: VehicleGeometry, options: AeroOptions, body: BodyAero, fins: list[tuple[str, FinAero]], parts: list[DragPart],
            base_area: float, brake_area: float | None) -> AeroTables:
    log_d = np.log10(body.profile.diameter)
    step = 0.05
    crossflow_mach = np.arange(0.0, body.crossflow_mach[-1] + step, step)
    t = AeroTables(
        mach=MACH, channels=np.zeros((len(MACH), 0)), channel_sizes=[], log_re=LOG_RE, ref_area=g.ref_area, ref_diameter=g.ref_diameter,
        base_area=base_area, separation=(float(np.log10(CROSSFLOW_TRANSITION[0]) - log_d), float(np.log10(CROSSFLOW_TRANSITION[1]) - log_d)),
        strip_z=body.strip_z, strip_area=body.strip_area, strip_tilt=body.strip_tilt,
        strip_reach=np.stack([body.strip_z, body.profile.length - body.strip_z]) / body.onset,
        crossflow_step=step, crossflow=np.stack([np.interp(crossflow_mach, body.crossflow_mach, c) for c in body.crossflow.T], axis=1),
        brake_area=brake_area, cp_override=options.cp_override, body=body, fin_sets=fins, parts=parts,
    )
    alike = np.zeros((0, 0))
    if fins:
        alike = _add_fins(t, fins, _rings(g.fins))
        _add_wakes(t, g.fins, [f for _, f in fins], alike)
        _add_body_vortices(t, g.fins, [f for _, f in fins], body.profile.diameter)
    blocks = [
        _body_channels(body),
        *_drag_channels(g, options, parts),
        _fin_channels(t, alike),
        np.zeros((len(MACH), 0)) if t.wash is None else t.wash.reshape(len(MACH), -1),
        (_centre(t) if options.cp_override is None else np.full(len(MACH), options.cp_override))[:, None],
    ]
    t.channels = np.concatenate(blocks, axis=1)
    t.channel_sizes = [b.shape[1] for b in blocks]
    return t


def _centre(t: AeroTables, correction: np.ndarray | float = 0.0) -> np.ndarray:
    """Centre of pressure as the incidence goes to zero, m. ``correction`` (2, M) is what a database
    adds to the slope of the normal force (m^2) and to that of its first moment (m^3)."""
    slope, moment = np.sum(list(small_angle(t).values()), axis=0) + correction
    return moment / np.where(np.abs(slope) < 1e-12, 1e-12, slope)


def _body_channels(body: BodyAero) -> np.ndarray:
    """Matrices taking ``[a, b]`` to ``[f, m]``: rows for a and b, columns for f and m.

    A slice of air the body passes through receives lateral momentum ``rho A(z) (a + z b)`` per
    unit length, A the apparent-mass area, and pushes back with its rate of change. The load
    ``k(z)`` of a steady incidence is twice the growth of A along the flow, so ``k`` fixes A. When
    the rocket turns while its CG flies straight, the cross-flow seen by a slice also changes
    because of its passage and because of the turning axis, by ``u b`` each. The sum leaves only
    what the last station sheds: pitch damping about the CG is ``k0 zc^2`` nose first and
    ``k0 (L - zc)^2`` tail first (over ``rho u / 2``), wherever the load acts. The force needed to
    accelerate the apparent mass itself, about the mass of air displaced, is left out.
    """
    k0, k1 = body.load.T
    r0, r1 = body.load_reversed
    length = body.profile.length
    forward = np.stack([k0, k1, -k1, 0.0 * k0], axis=1)
    reverse = np.array([r0, r1, 2.0 * length * r0 - r1, length**2 * r0])
    return np.concatenate(_halves(forward, np.broadcast_to(reverse, forward.shape)), axis=1)


def _drag_channels(g: VehicleGeometry, options: AeroOptions, parts: list[DragPart]) -> tuple[np.ndarray, np.ndarray]:
    """Axial terms with and without Reynolds-number dependence."""
    shape = (len(MACH), len(LOG_RE))
    if options.cd_override is not None:
        flat = np.full(len(MACH), options.cd_override * g.ref_area)
        return np.zeros((shape[0], 4 * shape[1])), flat[:, None] * [0.0, 1.0, 0.0, 0.0, 0.0]

    def total(kind: str, side: str, columns: int) -> np.ndarray:
        return sum((getattr(p, side) for p in parts if p.kind == kind), np.zeros((shape[0], columns)))

    base = _halves(total("base", "forward", shape[1]), total("base", "reverse", shape[1]))
    even, odd = _halves(total("pressure", "forward", 1), total("pressure", "reverse", 1))
    turn_x, turn_y = (sum((p.forward * p.lateral[k] for p in parts if p.kind == "pressure"), np.zeros((shape[0], 1))) for k in (0, 1))
    plain = np.concatenate([np.zeros_like(even), even, odd, turn_y, -turn_x], axis=1)
    spin = sum((p.forward * p.spin_radius**2 for p in parts if p.kind == "friction"), np.zeros(shape))
    return np.concatenate([total("friction", "forward", shape[1]), *base, spin], axis=1), plain


def _fin_channels(t: AeroTables, alike: np.ndarray) -> np.ndarray:
    """``FIN_CHANNELS`` columns for every fin, in the order ``AeroForces._fins`` unpacks them."""
    if not t.fin_sets:
        return np.zeros((len(MACH), 0))
    out = []
    for _, f in t.fin_sets:
        columns = [
            f.slope, f.upwash - 1.0, 1.0 + f.carry, f.carry * f.z_carry,
            2.0 * f.z_centroid - 0.5 * (f.z_ac + f.z_reversed), 0.5 * (f.z_ac - f.z_reversed),
            f.roll_radius, f.vortex, f.broadside, f.stall, f.cant_gain, np.full_like(f.slope, f.pitch_gain),
        ]
        out.append(np.repeat(np.stack(columns, axis=1)[:, :, None], f.count, axis=2))
    out = np.concatenate(out, axis=2)
    cant_gain, pitch_gain = out[:, -2], out[:, -1]
    mean = t.fin_cant @ alike
    out = np.concatenate([out, (cant_gain * mean + pitch_gain * (t.fin_cant - mean))[:, None]], axis=1)
    assert out.shape[1] == FIN_CHANNELS
    return out.reshape(len(MACH), -1)


def _add_fins(t: AeroTables, fins: list[tuple[str, FinAero]], rings: list[int]) -> np.ndarray:
    """Constant fin geometry, and how deflections of steerable fins spread over their rings.

    Returns the matrix (F, F) that replaces the value at every fin by the mean over its ring.
    """
    each = [(f, k) for _, f in fins for k in range(f.count)]
    angle = np.array([f.angles[k] for f, k in each])
    t.fin_count = len(each)
    t.fin_radius = np.array([f.radius for f, _ in each])
    t.fin_normal = np.stack([-np.sin(angle), np.cos(angle)])
    t.fin_radial = np.stack([np.cos(angle), np.sin(angle)]) * t.fin_radius
    t.fin_centroid = np.array([f.z_centroid for f, _ in each])
    t.fin_cant = np.array([np.sin(f.cant) for f, _ in each])
    ring = np.repeat(rings, [f.count for _, f in fins])
    together = ring[:, None] == ring
    alike = together / together.sum(axis=0)
    steered = [i for i, (f, _) in enumerate(each) if f.controlled]
    t.control_count = len(steered)
    t.mix_alike, t.mix_differing = alike[steered], (np.eye(len(each)) - alike)[steered]
    return alike


def _add_body_vortices(t: AeroTables, shapes: list[FinGeometry], fins: list[FinAero], diameter: float) -> None:
    """Let every fin set feel the vortices that leave the body ahead of it at incidence."""
    distance = t.strip_z - np.array([[f.z_centroid] for f in fins])
    wash = np.array([[body_vortex_wash(max(f.body_radius, 0.05 * f.span), f.span)] for f in shapes])
    t.vortex_wash, t.vortex_age = np.where(distance > 0.0, wash, 0.0), (distance / (_VORTEX_DRIFT * diameter)) ** 2
    t.of_set = np.repeat(np.eye(len(fins)), [f.count for f in fins], axis=1)


def _add_wakes(t: AeroTables, shapes: list[FinGeometry], fins: list[FinAero], alike: np.ndarray) -> None:
    """Let fins feel the wakes of the sets ahead of them, if there are any. Within a ring there are none.

    A wash is to the fins behind what a deflection of theirs would be: the part that is alike
    on a ring meets more resistance from the neighbours than the rest.
    """
    first = np.cumsum([0, *(f.count for f in fins)])
    force, roll, reach = np.zeros((3, t.fin_count, t.fin_count))
    for j, (ahead, a) in enumerate(zip(shapes, fins)):
        for i, (behind, b) in enumerate(zip(shapes, fins)):
            gap = a.z_trailing - b.z_centroid
            if gap > 0.0 and not alike[first[j], first[i]]:
                pair = slice(first[j], first[j + 1]), slice(first[i], first[i + 1])
                force[pair], roll[pair] = wake_wash(behind.body_radius, ahead.span, a.angles, behind.span, b.angles)
                reach[pair] = (gap / (_WAKE_DRIFT * ahead.span)) ** 2
    if not reach.any():
        return

    def per_fin(name: str) -> np.ndarray:
        return np.concatenate([np.broadcast_to(getattr(f, name), (f.count, len(MACH))) for f in fins]).T[:, None]

    itself = np.eye(t.fin_count)
    # Alike on a full ring it rolls the rocket and nothing else. On a lone fin it is the whole force.
    lone = np.hypot(*(t.fin_normal @ alike))
    common = (lone * force + (1.0 - lone) * roll) @ alike
    felt = common * per_fin("cant_gain") + force @ (itself - alike) * per_fin("pitch_gain")
    # A wake is as strong as what the wakes ahead of it have left to the fin that sheds it.
    t.wash = np.linalg.inv(itself - per_fin("slope").swapaxes(1, 2) * felt) - itself
    t.wake_reach = reach
