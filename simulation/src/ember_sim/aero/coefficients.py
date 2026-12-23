"""Static coefficients of a built model, for plots, tables and comparison with other codes."""

from __future__ import annotations

import numpy as np
import torch

from ..core.params import EpisodeParams
from ..core.types import AirState
from .database import AeroPoint
from .flow import standard_air
from .model import AeroForces
from .tables import small_angle


def static_coefficients(aero: AeroForces, mach, alpha, *, phi=0.0, altitude=0.0, exhaust_area=0.0, reynolds=None) -> dict[str, np.ndarray]:
    """Coefficients in steady flight, in the convention of ``aero.database``.

    Args:
        mach, alpha, phi: Mach number, total incidence and its roll direction (rad).
        altitude: height above sea level (m) in the 1976 standard atmosphere; sets the Reynolds number.
        exhaust_area: base area filled by burning nozzles, m^2.
        reynolds: Reynolds number on the reference diameter, instead of the one at ``altitude``.

    All of them broadcast together.

    Returns:
        ``ca``, ``cn``, ``cm`` (about the aft end), ``cy``, ``cl``; ``cd`` and ``lift`` along and
        across the airflow; ``cn_alpha`` (cn over alpha) and ``z_cp`` (m from the aft end, where the
        normal force acts; the moment of drag on off-axis parts is in ``cm`` only), both continued
        smoothly to zero incidence.
    """
    given = (mach, alpha, phi, altitude, exhaust_area, np.nan if reynolds is None else reynolds)
    given = np.broadcast_arrays(*(np.asarray(q, float) for q in given))
    shape = given[0].shape
    m, a, *rest = (q.ravel() for q in given)
    out = _evaluate(aero, m, a, *rest)
    # At zero incidence slope and centre of pressure are limits: take them at 0.01 deg.
    tilted = np.maximum(a, np.radians(0.01))
    near = _evaluate(aero, m, tilted, *rest)
    out["cn_alpha"], out["z_cp"] = near["cn"] / tilted, near["z_cp"]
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
        "cl": moment[:, 2] / (q_s * aero.ref_length),
        "z_cp": out.aux["cp"].cpu().double().numpy()[:, 0],
    }


def coefficients_at(aero: AeroForces, points: list[AeroPoint]) -> dict[str, np.ndarray]:
    """The model's own coefficients at the conditions of database samples."""

    def column(name: str) -> np.ndarray:
        return np.array([getattr(p, name) for p in points], float)  # a missing Reynolds number becomes NaN

    mach = column("mach")
    return _evaluate(aero, mach, column("alpha"), column("phi"), column("altitude"), np.zeros_like(mach), column("reynolds"))


def drag_breakdown(aero: AeroForces, mach, *, altitude=0.0, exhaust_area=0.0) -> dict[str, dict[str, np.ndarray]]:
    """Zero-incidence drag coefficient per component and mechanism.

    Returns ``{component: {"friction": (M,), "pressure": (M,), "base": (M,)}}`` on the reference
    area. The sum over everything is ``ca`` at zero incidence of the model without ``cd_override``
    or a database.
    """
    t, m = aero.tables, np.atleast_1d(np.asarray(mach, float))
    air = standard_air(altitude)
    log_re = np.log10(air["density"] * np.maximum(m, 1e-3) * air["sound_speed"] / air["viscosity"] + 1.0)
    out: dict[str, dict[str, np.ndarray]] = {}
    for p in t.parts:
        grid = np.broadcast_to(p.forward, (len(t.mach), len(t.log_re)))
        columns = np.stack([np.interp(m, t.mach, grid[:, j]) for j in range(grid.shape[1])], axis=1)
        value = np.array([np.interp(x, t.log_re, row) for x, row in zip(log_re, columns)]) / t.ref_area
        if p.kind == "base":
            value = value * max(0.0, 1.0 - exhaust_area / t.base_area)
        entry = out.setdefault(p.name, {k: np.zeros_like(m) for k in ("friction", "pressure", "base")})
        entry[p.kind] = entry[p.kind] + value
    return out


def stability_breakdown(aero: AeroForces, mach) -> dict[str, dict[str, np.ndarray]]:
    """Normal-force slope (per rad on the reference area) and centre of pressure (m from the
    aft end) at zero incidence, per component and in total, without ``cp_override`` or a
    database. Fins include the lift they hand over to the body."""
    t, m = aero.tables, np.atleast_1d(np.asarray(mach, float))
    items = small_angle(t)
    items["total"] = (sum(v[0] for v in items.values()), sum(v[1] for v in items.values()))
    out = {}
    for name, (slope, moment) in items.items():
        s, k = np.interp(m, t.mach, slope), np.interp(m, t.mach, moment)
        out[name] = {"cn_alpha": s / t.ref_area, "z_cp": k / np.where(np.abs(s) < 1e-15, np.nan, s)}
    return out
