"""Static coefficients of a built model, for plots, tables and comparison with other codes."""

from __future__ import annotations

import numpy as np
import torch

from ..core.params import EpisodeParams
from ..core.types import AirState
from ..geometry.model import FinGeometry, VehicleGeometry
from .body import body_profile
from .database import AeroPoint
from .flow import standard_air
from .model import AeroForces
from .tables import small_angle

#: Incidence that stands in for zero where a limit is taken, rad.
_TILT = np.radians(0.001)


def static_coefficients(aero: AeroForces, mach, alpha, *, phi=0.0, altitude=0.0, exhaust_area=0.0, reynolds=None) -> dict[str, np.ndarray]:
    """Coefficients in steady flight, in the convention of ``aero.database``.

    Args:
        mach, alpha, phi: Mach number, total incidence and its roll direction (rad).
        altitude: height above sea level (m) in the 1976 standard atmosphere; sets the Reynolds number.
        exhaust_area: base area filled by burning nozzles, m^2.
        reynolds: Reynolds number on the reference diameter, instead of the one at ``altitude``.

    All of them broadcast together.

    Returns:
        ``ca``, ``cn``, ``cm`` (about the aft end), ``cy``, ``cs``, ``cl``; ``cd`` and ``lift`` along
        and across the airflow; ``cn_alpha`` (cn over alpha) and ``z_cp`` (m from the aft end, where
        the normal force acts; the moment of drag on off-axis parts is in ``cm`` and ``cs`` only),
        both continued smoothly to zero incidence.
    """
    given = (mach, alpha, phi, altitude, exhaust_area, np.nan if reynolds is None else reynolds)
    given = np.broadcast_arrays(*(np.asarray(q, float) for q in given))
    shape = given[0].shape
    given = [q.ravel() for q in given]
    a = given[1]
    out = _evaluate(aero, *given)
    out["cn_alpha"] = out["cn"] / np.maximum(a, _TILT)
    still = a < _TILT
    if still.any():
        # Limits, from two opposite tilts: that cancels a load which is there without incidence, such
        # as that of a single canted fin.
        m, _, roll, *rest = (q[still] for q in given)
        tilts = [_evaluate(aero, m, np.full_like(m, _TILT), roll + turn, *rest) for turn in (0.0, np.pi)]
        cn, cm = (0.5 * (tilts[0][k] + tilts[1][k]) for k in ("cn", "cm"))
        out["cn_alpha"][still], out["z_cp"][still] = cn / _TILT, aero.ref_length * cm / cn
    out["cd"] = out["ca"] * np.cos(a) + out["cn"] * np.sin(a)
    out["lift"] = out["cn"] * np.cos(a) - out["ca"] * np.sin(a)
    return {k: v.reshape(shape) for k, v in out.items()}


def _evaluate(aero: AeroForces, mach, alpha, phi, altitude, exhaust_area, reynolds) -> dict[str, np.ndarray]:
    """Run the model on arrays of shape (N,). Where ``reynolds`` is NaN the altitude decides."""
    n = len(mach)
    air = standard_air(altitude)
    speed = np.maximum(mach, 1e-3) * air["sound_speed"]
    viscosity = air["density"] * speed * aero.ref_length / reynolds
    air["viscosity"] = np.where(np.isnan(viscosity), air["viscosity"], viscosity)
    like = aero.to_axis

    def tensor(value, width: int = 1) -> torch.Tensor:
        columns = np.broadcast_to(np.asarray(value, float).reshape(-1, 1), (n, width))
        return torch.as_tensor(columns.copy(), dtype=like.dtype, device=like.device)

    c, s = np.cos(phi), np.sin(phi)
    v = speed[:, None] * np.stack([np.sin(alpha) * c, np.sin(alpha) * s, np.cos(alpha)], axis=1)
    state = AirState(*(tensor(air[k]) for k in ("density", "pressure", "temperature", "sound_speed", "viscosity")), tensor(0.0, 3), tensor(0.0, 3))
    with torch.no_grad():
        out = aero.loads(state, torch.as_tensor(v, dtype=like.dtype, device=like.device), tensor(0.0, 3), tensor(0.0, 3),
                         EpisodeParams.nominal(n, device=like.device, dtype=like.dtype), exhaust_area=tensor(exhaust_area))
    force, moment = out.force_b.cpu().double().numpy(), out.moment_b.cpu().double().numpy()
    q_s = 0.5 * air["density"] * speed**2 * aero.ref_area
    return {
        "ca": -force[:, 2] / q_s,
        "cn": -(force[:, 0] * c + force[:, 1] * s) / q_s,
        "cy": (force[:, 0] * s - force[:, 1] * c) / q_s,
        "cm": -(moment[:, 1] * c - moment[:, 0] * s) / (q_s * aero.ref_length),
        "cs": (moment[:, 0] * c + moment[:, 1] * s) / (q_s * aero.ref_length),
        "cl": moment[:, 2] / (q_s * aero.ref_length),
        "z_cp": out.aux["cp"].cpu().double().numpy()[:, 0],
    }


def coefficients_at(aero: AeroForces, points: list[AeroPoint]) -> dict[str, np.ndarray]:
    """The model's own coefficients at the conditions of database samples."""

    def column(name: str) -> np.ndarray:
        return np.array([getattr(p, name) for p in points], float)  # a missing Reynolds number becomes NaN

    exhaust = np.where([p.power_on for p in points], column("exhaust_area"), 0.0)
    return _evaluate(aero, column("mach"), column("alpha"), column("phi"), column("altitude"), exhaust, column("reynolds"))


def drag_breakdown(aero: AeroForces, mach, *, altitude=0.0, exhaust_area=0.0) -> dict[str, dict[str, np.ndarray]]:
    """Zero-incidence drag coefficient per component and mechanism.

    Returns ``{component: {"friction": (M,), "pressure": (M,), "base": (M,)}}`` on the reference
    area, times the ``drag_factor`` of the vehicle. The sum over everything is ``ca`` at zero incidence of
    the model without ``cd_override`` or a database.
    """
    t, m = aero.tables, np.atleast_1d(np.asarray(mach, float))
    air = standard_air(altitude)
    log_re = np.log10(air["density"] * np.maximum(m, 1e-3) * air["sound_speed"] / air["viscosity"] + 1.0)
    out: dict[str, dict[str, np.ndarray]] = {}
    for p in t.parts:
        grid = np.broadcast_to(p.forward, (len(t.mach), len(t.log_re)))
        columns = np.stack([np.interp(m, t.mach, grid[:, j]) for j in range(grid.shape[1])], axis=1)
        value = aero.drag_factor * np.array([np.interp(x, t.log_re, row) for x, row in zip(log_re, columns)]) / t.ref_area
        if p.kind == "base":
            value = value * max(0.0, 1.0 - exhaust_area / t.base_area)
        entry = out.setdefault(p.name, {k: np.zeros_like(m) for k in ("friction", "pressure", "base")})
        entry[p.kind] = entry[p.kind] + value
    return out


def stability_breakdown(aero: AeroForces, mach) -> dict[str, dict[str, np.ndarray]]:
    """Normal-force slope (per rad on the reference area) and centre of pressure (m from the
    aft end) at zero incidence, per component and in total, without ``cp_override`` or a
    database. Fins include the lift they hand over to the body, less what the wakes of fins ahead
    of them take."""
    t, m = aero.tables, np.atleast_1d(np.asarray(mach, float))
    items = small_angle(t)
    items["total"] = (sum(v[0] for v in items.values()), sum(v[1] for v in items.values()))
    out = {}
    for name, (slope, moment) in items.items():
        s, k = np.interp(m, t.mach, slope), np.interp(m, t.mach, moment)
        out[name] = {"cn_alpha": s / t.ref_area, "z_cp": k / np.where(np.abs(s) < 1e-15, np.nan, s)}
    return out


# --- how far to trust them ------------------------------------------------------------------------------------------------
# What wind tunnels say about rockets of the same kind; ``tests/aero/test_model_validation.py`` has the readings.


def centre_doubt(g: VehicleGeometry) -> float:
    """How far off the model's centre of pressure may be at small incidence below Mach 1: one standard deviation, in calibres.

    * 0.15 for fins on a tube;
    * 0.5 for fins that stand on a boat-tail or end less than a diameter ahead of one, and then nearly always to the
      unsafe side. Only the Arcas Robin was measured: at Mach 0.8 and 0.9 its centre lies 0.2 to 0.6 calibres ahead of the
      computed one over 4 deg of incidence, and 1.0 to 1.3 ahead over 2 deg. Potential flow does not explain it: the panel
      method gives even more lift to fins on or ahead of a boat-tail. The boundary layer must take it, by an amount that nobody has
      measured on another shape. So the model only withholds from the body the lift that would fall on dead air
      (``build._attached_behind``);
    * 0.4 without fins, where the body has little lift and a small part of it far aft counts.
    """
    return 0.4 if not g.fins else 0.5 if _fins_by_a_boattail(g) else 0.15


def side_force_doubt(g: VehicleGeometry) -> float:
    """How far off the model's normal force may be below Mach 1: one standard deviation, as a fraction.

    * 0.06 for fins on a tube at small incidence, where such rockets fly;
    * 0.12 for fins on or right ahead of a boat-tail;
    * 0.12 without fins. At small incidence it is half of that, but a slow rocket that has to be steered meets 10 to 25 deg in every
      gust. There the wake decides, and between Reynolds numbers of 1.5 and 3.5e5 on the diameter tunnels disagree by a factor of 1.5.
    """
    return 0.06 if g.fins and not _fins_by_a_boattail(g) else 0.12


def _fins_by_a_boattail(g: VehicleGeometry) -> bool:
    """Whether fins stand on a part of the body that tapers toward the tail, or end less than a diameter ahead of one."""
    p = body_profile(g)

    def tapers(fin: FinGeometry) -> bool:
        front = p.length - fin.z_root_le
        radius = np.interp(np.linspace(front, front + fin.root_chord + p.diameter, 100), p.x, p.r)
        return bool(radius.min() < 0.98 * radius[0])

    return any(map(tapers, g.fins))
