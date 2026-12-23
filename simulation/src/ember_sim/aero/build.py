"""Compiles a vehicle's external shape into the run-time aerodynamic model."""

from __future__ import annotations

import numpy as np

from ..geometry.model import FinGeometry, VehicleGeometry
from ..spec.vehicle import AeroOptions
from .body import CROSSFLOW_TRANSITION, BodyAero, Profile, body_aero
from .coefficients import coefficients_at
from .correction import fit_correction
from .database import AeroDatabase
from .drag import DragPart, drag_parts
from .fins import FinAero, fin_aero
from .model import AeroForces
from .tables import FIN_CHANNELS, AeroTables, small_angle

#: Mach grid of the lookup tables. Flight beyond the end uses the last values.
MACH = np.linspace(0.0, 5.0, 201)
#: log10 of the Reynolds number per metre.
LOG_RE = np.linspace(2.0, 9.0, 36)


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
        options: strips, laminar fraction and the testing overrides. The file named by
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
    fins = [(f.name, fin_aero(f, MACH, _cylinder_behind(body.profile, f))) for f in g.fins]
    parts, base_area = drag_parts(g, body.profile, body.supersonic, MACH, 10.0**LOG_RE, options.laminar_fraction)
    model = AeroForces(_tables(g, options, body, fins, parts, base_area, brake_area))
    if database is not None:
        model.correction = fit_correction(database, lambda points: coefficients_at(model, points), g.ref_area, g.ref_diameter)
    return model


def _cylinder_behind(p: Profile, fin: FinGeometry) -> float:
    """Length of constant-radius body from the fin's root leading edge aft, m."""
    start = p.length - fin.z_root_le
    x = np.linspace(start, p.length, 200)
    narrower = np.interp(x, p.x, p.r) < 0.98 * fin.body_radius
    end = x[np.argmax(narrower)] if narrower.any() else p.length
    return float(max(end - start, 0.0))


def _halves(forward: np.ndarray, reverse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half the sum and half the difference: ``even |u| + odd u`` is the nose-first value for
    positive ``u`` and the tail-first one for negative ``u``."""
    return 0.5 * (forward + reverse), 0.5 * (forward - reverse)


def _tables(g: VehicleGeometry, options: AeroOptions, body: BodyAero, fins: list[tuple[str, FinAero]], parts: list[DragPart],
            base_area: float, brake_area: float | None) -> AeroTables:
    log_d = np.log10(body.profile.diameter)
    step = 0.05
    crossflow_mach = np.arange(0.0, body.crossflow_mach[-1] + step, step)
    laminar, turbulent = (np.interp(crossflow_mach, body.crossflow_mach, body.crossflow[:, k]) for k in (0, 1))
    t = AeroTables(
        mach=MACH, channels=np.zeros((len(MACH), 0)), channel_sizes=[], log_re=LOG_RE, ref_area=g.ref_area, ref_diameter=g.ref_diameter,
        base_area=base_area, separation=(float(np.log10(CROSSFLOW_TRANSITION[0]) - log_d), float(np.log10(CROSSFLOW_TRANSITION[1]) - log_d)),
        strip_z=body.strip_z, strip_area=body.strip_area, strip_tilt=body.strip_tilt,
        crossflow_step=step, crossflow=np.stack([turbulent, laminar - turbulent], axis=1),
        brake_area=brake_area, cp_override=options.cp_override, body=body, fin_sets=fins, parts=parts,
    )
    slopes = small_angle(t)
    slope, moment = sum(v[0] for v in slopes.values()), sum(v[1] for v in slopes.values())
    blocks = [
        _body_channels(body),
        *_drag_channels(g, options, parts),
        _fin_channels(fins),
        (moment / np.where(np.abs(slope) < 1e-12, 1e-12, slope))[:, None],
    ]
    t.channels = np.concatenate(blocks, axis=1)
    t.channel_sizes = [b.shape[1] for b in blocks]
    if fins:
        _add_fins(t, fins)
    return t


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
        return np.zeros((shape[0], 3 * shape[1])), flat[:, None] * [0.0, 1.0, 0.0, 0.0, 0.0]

    def total(kind: str, side: str, columns: int) -> np.ndarray:
        return sum((getattr(p, side) for p in parts if p.kind == kind), np.zeros((shape[0], columns)))

    base = _halves(total("base", "forward", shape[1]), total("base", "reverse", shape[1]))
    even, odd = _halves(total("pressure", "forward", 1), total("pressure", "reverse", 1))
    turn_x, turn_y = (sum((p.forward * p.lateral[k] for p in parts if p.kind == "pressure"), np.zeros((shape[0], 1))) for k in (0, 1))
    plain = np.concatenate([np.zeros_like(even), even, odd, turn_y, -turn_x], axis=1)
    return np.concatenate([total("friction", "forward", shape[1]), *base], axis=1), plain


def _fin_channels(fins: list[tuple[str, FinAero]]) -> np.ndarray:
    """``FIN_CHANNELS`` columns for every fin, in the order ``AeroForces._fins`` unpacks them."""
    if not fins:
        return np.zeros((len(MACH), 0))
    out = []
    for _, f in fins:
        columns = [
            f.slope, f.upwash - 1.0, 1.0 + f.carry, f.carry * f.z_carry,
            2.0 * f.z_centroid - 0.5 * (f.z_ac + f.z_reversed), 0.5 * (f.z_ac - f.z_reversed),
            f.cant_gain, np.full_like(f.slope, f.pitch_gain), f.roll_radius, f.vortex, f.broadside, f.stall,
        ]
        assert len(columns) == FIN_CHANNELS
        out.append(np.repeat(np.stack(columns, axis=1)[:, :, None], f.count, axis=2))
    return np.concatenate(out, axis=2).reshape(len(MACH), -1)


def _add_fins(t: AeroTables, fins: list[tuple[str, FinAero]]) -> None:
    """Constant fin geometry, and how deflections of steerable fins spread over their sets."""
    each = [(f, k) for _, f in fins for k in range(f.count)]
    angle = np.array([f.angles[k] for f, k in each])
    t.fin_count = len(each)
    t.fin_radius = np.array([f.radius for f, _ in each])
    t.fin_normal = np.stack([-np.sin(angle), np.cos(angle)])
    t.fin_radial = np.stack([np.cos(angle), np.sin(angle)]) * t.fin_radius
    t.fin_centroid = np.array([f.z_centroid for f, _ in each])
    t.fin_cant = np.array([np.sin(f.cant) for f, _ in each])
    steered = [i for i, (f, _) in enumerate(each) if f.controlled]
    t.control_count = len(steered)
    own, mean = np.zeros((len(steered), len(each))), np.zeros((len(steered), len(each)))
    for row, i in enumerate(steered):
        own[row, i] = 1.0
        mean[row, [j for j, (f, _) in enumerate(each) if f is each[i][0]]] = 1.0 / each[i][0].count
    t.mix_alike, t.mix_differing = mean, own - mean
