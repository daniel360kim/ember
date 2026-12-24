"""Aerodynamic coefficient samples from any source, in one convention.

Every fidelity level (engineering method, panel method, built-in CFD, SU2, wind tunnel)
writes an :class:`AeroDatabase`; the flight model blends the samples over its built-in
prediction. Convention, with ``v`` the velocity of the vehicle relative to the air in body
axes and ``q = rho |v|^2 / 2``::

    v   = |v| (sin(alpha) cos(phi), sin(alpha) sin(phi), cos(alpha))
    F_b = -q S (cn cos(phi) - cy sin(phi),  cn sin(phi) + cy cos(phi),  ca)
    cm  = pitching moment about the aft end z = 0 over q S d, positive when the normal
          force acts ahead of it, so the centre of pressure is  z_cp = d cm / cn
    cl  = roll moment about +z over q S d
    cs  = moment of the side force about z = 0 over q S d, so it acts at z = d cs / cy

``alpha`` in [0, pi], ``S`` and ``d`` are ``VehicleGeometry.ref_area`` and ``ref_diameter``.
NaN means "this source does not know": the panel method leaves ``ca`` NaN, because potential
flow has no drag. In files NaN is written as null.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..geometry.model import VehicleGeometry
from ..runs import json_safe


def geometry_key(g: VehicleGeometry) -> str:
    """Fingerprint of the external shape, to notice a database computed for another rocket."""
    h = hashlib.sha256()
    for s in g.segments:
        h.update(np.round(np.concatenate([s.z, s.r]), 6).tobytes())
    for f in g.fins:
        h.update(f.section.encode())
        h.update(np.round([f.count, f.z_root_le, f.thickness, f.cant, f.rotation, f.body_radius, *np.ravel(f.outline)], 6).tobytes())
    if g.mesh is not None:      # a skin from CAD has more to it than the body and fins recognised in it
        h.update(np.round(g.mesh.vertices[g.mesh.faces], 6).tobytes())
    return h.hexdigest()[:16]


@dataclass
class AeroPoint:
    mach: float
    alpha: float                 # rad
    ca: float
    cn: float
    cm: float
    phi: float = 0.0             # rad
    cy: float = 0.0
    cl: float = 0.0
    cs: float = 0.0
    reynolds: float | None = None  # on ref_diameter
    altitude: float = 0.0        # m, sets Reynolds number when it is not given
    power_on: bool = False
    exhaust_area: float = 0.0    # m^2 of base filled by exhaust when power_on
    source: str = ""             # "panel", "lbm", "euler", "su2-rans", "tunnel", ...; see ``correction.INVISCID``
    meta: dict = field(default_factory=dict)


@dataclass
class AeroDatabase:
    ref_area: float
    ref_diameter: float
    points: list[AeroPoint] = field(default_factory=list)
    geometry: str = ""           # geometry_key of the shape it was computed for
    description: str = ""

    @classmethod
    def for_geometry(cls, g: VehicleGeometry, description: str = "") -> "AeroDatabase":
        return cls(g.ref_area, g.ref_diameter, geometry=geometry_key(g), description=description)

    def matches(self, g: VehicleGeometry) -> bool:
        return not self.geometry or self.geometry == geometry_key(g)

    def array(self, name: str) -> np.ndarray:
        return np.array([getattr(p, name) if getattr(p, name) is not None else np.nan for p in self.points], float)

    def merged(self, other: "AeroDatabase") -> "AeroDatabase":
        """Points of both, rescaled to this database's reference quantities."""
        ka, longer = other.ref_area / self.ref_area, other.ref_diameter / self.ref_diameter
        kd = ka * longer
        moved = [AeroPoint(**{**asdict(p), "ca": p.ca * ka, "cn": p.cn * ka, "cy": p.cy * ka, "cm": p.cm * kd, "cl": p.cl * kd, "cs": p.cs * kd,
                              "reynolds": None if p.reynolds is None else p.reynolds / longer}) for p in other.points]
        return AeroDatabase(self.ref_area, self.ref_diameter, self.points + moved, self.geometry, self.description)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(json_safe(asdict(self)), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AeroDatabase":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        coefficients = ("ca", "cn", "cm", "cy", "cl", "cs")
        d["points"] = [AeroPoint(**{k: np.nan if v is None and k in coefficients else v for k, v in p.items()}) for p in d["points"]]
        return cls(**d)
